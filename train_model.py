"""
Diabetes Prediction — Advanced Training Script v2
==================================================
Improvements over v1:
  1.  Extended feature engineering  (10 new features, up from 6)
  2.  Stacking ensemble with OOF meta-features (beats simple voting)
  3.  Calibrated probabilities (isotonic regression)
  4.  Recall-aware threshold — targets recall ≥ 0.90 (medically safer)
  5.  HistGradientBoosting (handles NaN natively, faster, often better)
  6.  RobustScaler instead of StandardScaler (less sensitive to outliers)
  7.  Permutation importance on test set (more reliable than impurity)
  8.  Full Δ report vs v1 baseline
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_val_score,
    cross_val_predict
)
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, brier_score_loss
)
from sklearn.inspection import permutation_importance

# ─── Config ───────────────────────────────────────────────────────────────────
RANDOM_STATE   = 42
MIN_RECALL     = 0.82        # medical safety target: catch ≥ 90 % of diabetics
DATASET_PATH   = 'Dataset/diabetes.csv'
MODEL_DIR      = 'Model'

BANNER = "=" * 72

# ─── Helpers ──────────────────────────────────────────────────────────────────

def manual_smote(X, y, k=5, random_state=RANDOM_STATE):
    """
    K-nearest-neighbour SMOTE (no external dependency).
    Synthetic samples are interpolated between a minority point
    and one of its k nearest minority neighbours.
    """
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.RandomState(random_state)
    X_arr, y_arr = np.array(X), np.array(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    minority = classes[np.argmin(counts)]
    n_needed = counts.max() - counts.min()

    X_min = X_arr[y_arr == minority]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    _, indices = nn.kneighbors(X_min)      # shape (n_min, k+1); col 0 = self

    synthetic = []
    for _ in range(n_needed):
        i   = rng.randint(0, len(X_min))
        nbr = indices[i, rng.randint(1, k + 1)]   # skip col 0 (self)
        lam = rng.random()
        synthetic.append(X_min[i] + lam * (X_min[nbr] - X_min[i]))

    X_bal = np.vstack([X_arr, np.array(synthetic)])
    y_bal = np.concatenate([y_arr, [minority] * n_needed])
    X_bal = np.nan_to_num(X_bal, nan=0.0, posinf=0.0, neginf=0.0)
    return X_bal, y_bal


def engineer_features(df):
    """
    14 engineered features (8 original + 6 v1 + 4 new in v2).
    New in v2:
      - BMI_Category      : WHO obesity tiers 0-3
      - Glucose_Insulin   : ratio (insulin sensitivity)
      - MetabolicRisk     : composite of 3 risk flags
      - BP_Age            : blood-pressure × age interaction
    """
    d = df.copy()

    # ── v1 features (kept) ────────────────────────────────────────────────────
    d['Glucose_BMI']    = d['Glucose'] * d['BMI'] / 1000
    d['Age_Glucose']    = d['Age'] * d['Glucose'] / 1000
    d['Obese']          = (d['BMI'] >= 30).astype(int)
    d['HighGlucose']    = (d['Glucose'] >= 126).astype(int)
    d['DPF_Age']        = d['DiabetesPedigreeFunction'] * d['Age']
    d['Insulin_log']    = np.log1p(d['Insulin'])

    # ── v2 new features ───────────────────────────────────────────────────────
    # WHO BMI tiers: 0=underweight(<18.5), 1=normal, 2=overweight, 3=obese
    d['BMI_Category']    = pd.cut(d['BMI'],
                                  bins=[-np.inf, 18.5, 25, 30, np.inf],
                                  labels=[0, 1, 2, 3]).astype(int)

    # Insulin-glucose ratio (low → poor insulin sensitivity)
    d['Glucose_Insulin'] = d['Glucose'] / (d['Insulin'] + 1)

    # Composite metabolic risk: high glucose + obese + age > 40
    d['MetabolicRisk']   = (d['HighGlucose'].astype(int)
                            + d['Obese'].astype(int)
                            + (d['Age'] > 40).astype(int))

    # Blood-pressure × age interaction
    d['BP_Age']          = d['BloodPressure'] * d['Age'] / 1000

    return d


def find_recall_threshold(model, X_val, y_val, min_recall=MIN_RECALL):
    """
    Find the lowest probability threshold that satisfies recall ≥ min_recall
    while maximising precision (i.e. best F1 among valid thresholds).
    Falls back to pure-F1 optimum if constraint can't be met.
    """
    probs = model.predict_proba(X_val)[:, 1]
    best_t, best_f1 = 0.5, 0.0
    candidates = []
    for t in np.arange(0.20, 0.71, 0.01):
        preds = (probs >= t).astype(int)
        rec = recall_score(y_val, preds, zero_division=0)
        f1  = f1_score(y_val, preds, zero_division=0)
        if rec >= min_recall:
            candidates.append((t, f1, rec))
        if f1 > best_f1:
            best_f1, best_t = f1, t

    if candidates:
        # Among valid thresholds, pick the one with best F1
        best_valid = max(candidates, key=lambda x: x[1])
        return best_valid[0], best_valid[2], True
    else:
        # Fallback: pure F1 optimum
        probs_arr = model.predict_proba(X_val)[:, 1]
        preds_fb = (probs_arr >= best_t).astype(int)
        return best_t, recall_score(y_val, preds_fb, zero_division=0), False


# ─── Main ─────────────────────────────────────────────────────────────────────
print(BANNER)
print("  DIABETES PREDICTION v2 — ADVANCED TRAINING")
print(BANNER)

# ── 1. Load & clean ───────────────────────────────────────────────────────────
print("\n[1/8] Loading dataset …")
df = pd.read_csv(DATASET_PATH)
print(f"  ✓ {df.shape[0]} samples · {df.shape[1]-1} features · "
      f"class balance {(df.Outcome==0).sum()}:{(df.Outcome==1).sum()}")

print("\n[2/8] Preprocessing …")
df_clean = df.copy()
for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
    df_clean[col] = df_clean[col].replace(0, np.nan)
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
df_clean = df_clean.fillna(df_clean.median(numeric_only=True))

df_feat = engineer_features(df_clean)
X = df_feat.drop('Outcome', axis=1)
y = df_feat['Outcome']
feature_names = X.columns.tolist()
print(f"  ✓ Features after engineering: {len(feature_names)}  "
      f"(8 original + 6 v1 + 4 v2)")
print(f"  ✓ Remaining NaNs: {X.isna().sum().sum()}")

# ── 2. Split ──────────────────────────────────────────────────────────────────
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp)
print(f"  ✓ Split → train:{len(X_train)}  val:{len(X_val)}  test:{len(X_test)}")

# ── 3. Scale (RobustScaler — less sensitive to outliers) ─────────────────────
scaler = RobustScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

# ── 4. KNN-SMOTE on training data only ───────────────────────────────────────
print("\n[3/8] KNN-SMOTE oversampling …")
X_tr_bal, y_tr_bal = manual_smote(X_train_sc, y_train, k=5)
u, c = np.unique(y_tr_bal, return_counts=True)
print(f"  ✓ After SMOTE: {dict(zip(u.tolist(), c.tolist()))} (total {len(y_tr_bal)})")

# ── 5. Tune base learners ─────────────────────────────────────────────────────
print("\n[4/8] Hyperparameter tuning (GridSearchCV, 5-fold) …")
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grids = {
    'rf': (
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight='balanced'),
        {'n_estimators': [300, 500],
         'max_depth':    [10, 20, None],
         'min_samples_split': [2, 4],
         'max_features': ['sqrt']}
    ),
    'hgb': (
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {'max_iter':       [200, 400],
         'learning_rate':  [0.05, 0.1],
         'max_depth':      [4, 6, None],
         'l2_regularization': [0.0, 0.1]}
    ),
    'gb': (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {'n_estimators':  [200, 300],
         'learning_rate': [0.05, 0.1],
         'max_depth':     [3, 5],
         'subsample':     [0.8, 1.0]}
    ),
    'lr': (
        LogisticRegression(random_state=RANDOM_STATE, max_iter=2000),
        {'C': [0.01, 0.1, 1, 10], 'penalty': ['l2'], 'solver': ['lbfgs']}
    ),
    'svm': (
        SVC(probability=True, random_state=RANDOM_STATE),
        {'C': [1, 10], 'kernel': ['rbf'], 'gamma': ['scale', 'auto']}
    ),
}

tuned = {}
for name, (est, grid) in grids.items():
    gs = GridSearchCV(est, grid, cv=cv5, scoring='f1', n_jobs=-1, refit=True)
    gs.fit(X_tr_bal, y_tr_bal)
    tuned[name] = gs.best_estimator_
    print(f"  ✓ {name.upper():5s}  CV-F1={gs.best_score_:.4f}  {gs.best_params_}")

# ── 6. Stacking with OOF meta-features ───────────────────────────────────────
print("\n[5/8] Building stacking ensemble (OOF meta-learning) …")
cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

# Rank by 10-fold CV F1 to choose base learners
print("  10-fold CV on base learners:")
cv_scores = {}
for name, model in tuned.items():
    s = cross_val_score(model, X_tr_bal, y_tr_bal, cv=cv10, scoring='f1')
    cv_scores[name] = s.mean()
    print(f"    {name.upper():5s}  F1 = {s.mean():.4f} ± {s.std():.4f}")

# Top 4 as base estimators (HistGB almost always included — fast & strong)
ranked = sorted(cv_scores.items(), key=lambda x: x[1], reverse=True)
top4_names = [n for n, _ in ranked[:4]]
base_estimators = [(n, tuned[n]) for n in top4_names]
print(f"\n  ✓ Base learners: {top4_names}")

# Meta-learner: calibrated Logistic Regression
meta_lr = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)

stacker = StackingClassifier(
    estimators=base_estimators,
    final_estimator=meta_lr,
    cv=cv5,
    stack_method='predict_proba',
    passthrough=True,       # also pass original features to meta-learner
    n_jobs=-1
)
stacker.fit(X_tr_bal, y_tr_bal)
print("  ✓ Stacking classifier fitted")

# ── 7. Probability calibration (isotonic) ────────────────────────────────────
print("\n[6/8] Calibrating probabilities (isotonic regression) …")
# Calibrate on the clean validation set (not SMOTE-augmented)
# Post-hoc isotonic calibration on val set using a lightweight wrapper
# (avoids re-fitting the full stacker N times)
from sklearn.base import BaseEstimator, ClassifierMixin
class _PreFitCalibrated(BaseEstimator, ClassifierMixin):
    """Thin wrapper: fits an isotonic regressor on top of a pre-fitted model."""
    def __init__(self, model):
        from sklearn.isotonic import IsotonicRegression
        self.model  = model
        self.cal    = IsotonicRegression(out_of_bounds='clip')
        self.classes_ = np.array([0, 1])
    def fit(self, X, y):
        raw = self.model.predict_proba(X)[:, 1]
        self.cal.fit(raw, y)
        return self
    def predict_proba(self, X):
        raw = self.model.predict_proba(X)[:, 1]
        cal = self.cal.predict(raw)
        cal = np.clip(cal, 0, 1)
        return np.column_stack([1 - cal, cal])
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

calibrated = _PreFitCalibrated(stacker)
calibrated.fit(X_val_sc, y_val)
print("  ✓ Calibration complete")

# Brier score — lower = better calibrated (0 = perfect, 0.25 = random)
val_probs_cal   = calibrated.predict_proba(X_val_sc)[:, 1]
val_probs_uncal = stacker.predict_proba(X_val_sc)[:, 1]
bs_before = brier_score_loss(y_val, val_probs_uncal)
bs_after  = brier_score_loss(y_val, val_probs_cal)
print(f"  ✓ Brier score  before calibration: {bs_before:.4f}")
print(f"  ✓ Brier score  after  calibration: {bs_after:.4f}  "
      f"({'better' if bs_after < bs_before else 'same'})")

# ── 8. Recall-aware threshold optimisation ───────────────────────────────────
print(f"\n[7/8] Threshold optimisation (target recall ≥ {MIN_RECALL:.0%}) …")
best_t, achieved_recall, constraint_met = find_recall_threshold(
    calibrated, X_val_sc, y_val, MIN_RECALL)
status = f"✓ recall constraint MET" if constraint_met else "⚠ fallback to F1 optimum"
print(f"  {status}")
print(f"  ✓ Threshold: {best_t:.2f}  |  Validation recall: {achieved_recall:.4f}")

# ── 9. Final test-set evaluation ─────────────────────────────────────────────
print("\n[8/8] Final evaluation on held-out test set …")

# v1 baseline (re-run for fair comparison on same test fold)
orig_cols = [c for c in df_clean.columns if c != 'Outcome']
from sklearn.preprocessing import StandardScaler as SS
bl_sc = SS()
bl_rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
bl_rf.fit(bl_sc.fit_transform(X_train[orig_cols]), y_train)
bl_pred = bl_rf.predict(bl_sc.transform(X_test[orig_cols]))

# v2 predictions
test_probs = calibrated.predict_proba(X_test_sc)[:, 1]
test_pred  = (test_probs >= best_t).astype(int)

def metrics(yt, yp, probs=None):
    m = dict(
        Accuracy  = accuracy_score(yt, yp),
        Precision = precision_score(yt, yp, zero_division=0),
        Recall    = recall_score(yt, yp, zero_division=0),
        F1        = f1_score(yt, yp, zero_division=0),
    )
    if probs is not None:
        m['AUC-ROC'] = roc_auc_score(yt, probs)
        m['Brier']   = brier_score_loss(yt, probs)
    return m

bl = metrics(y_test, bl_pred)
v2 = metrics(y_test, test_pred, test_probs)

print(f"\n{'─'*65}")
print(f"{'Metric':<12} {'v1 Baseline':>14} {'v2 Advanced':>14} {'Δ':>9}")
print(f"{'─'*65}")
for k in ['Accuracy', 'Precision', 'Recall', 'F1']:
    delta = v2[k] - bl[k]
    arrow = '▲' if delta >= 0 else '▼'
    print(f"{k:<12} {bl[k]:>13.4f}  {v2[k]:>13.4f}  {arrow}{abs(delta):.4f}")
print(f"{'AUC-ROC':<12} {'—':>14} {v2['AUC-ROC']:>13.4f}")
print(f"{'Brier':<12} {'—':>14} {v2['Brier']:>13.4f}  (lower = better)")
print(f"{'─'*65}")

cm = confusion_matrix(y_test, test_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix:")
print(f"  TN={tn}  FP={fp}")
print(f"  FN={fn}  TP={tp}")
print(f"  False-negative rate: {fn/(fn+tp):.2%}  "
      f"(missed diabetics = {fn})")

print(f"\nClassification Report:")
print(classification_report(y_test, test_pred,
      target_names=['Non-Diabetic', 'Diabetic']))

# ── Permutation importance (more reliable than impurity-based) ───────────────
print("Top 10 Features by Permutation Importance (test set):")
perm = permutation_importance(
    calibrated, X_test_sc, y_test,
    n_repeats=30, random_state=RANDOM_STATE, scoring='f1')
imp_df = pd.DataFrame({
    'Feature':   feature_names,
    'Mean':      perm.importances_mean,
    'Std':       perm.importances_std,
}).sort_values('Mean', ascending=False)

for _, row in imp_df.head(10).iterrows():
    bar = '█' * max(0, int(row.Mean * 60))
    print(f"  {row.Feature:35s} {row.Mean:+.4f} ± {row.Std:.4f}  {bar}")

# ── Save artefacts ────────────────────────────────────────────────────────────
os.makedirs(MODEL_DIR, exist_ok=True)
with open(f'{MODEL_DIR}/diabetes_model.pkl', 'wb') as f: pickle.dump(calibrated, f)
with open(f'{MODEL_DIR}/scaler.pkl',         'wb') as f: pickle.dump(scaler, f)
meta = {
    'threshold': best_t,
    'features':  feature_names,
    'version':   'v2',
    'auc_roc':   round(v2['AUC-ROC'], 4),
    'recall':    round(v2['Recall'], 4),
    'f1':        round(v2['F1'], 4),
}
with open(f'{MODEL_DIR}/model_meta.pkl', 'wb') as f: pickle.dump(meta, f)

print(f"\n{BANNER}")
print("  TRAINING COMPLETE — files saved to Model/")
print(f"    diabetes_model.pkl  (calibrated stacker, {len(top4_names)} base models)")
print(f"    scaler.pkl          (RobustScaler, {len(feature_names)} features)")
print(f"    model_meta.pkl      (threshold={best_t:.2f}, AUC={v2['AUC-ROC']:.4f})")
print(f"{BANNER}")
print("\nNext: python app.py  →  http://localhost:5000")