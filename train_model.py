"""
Improved Diabetes Prediction Model Training
============================================
Improvements over baseline:
  1. Manual SMOTE-style oversampling for class balancing
  2. Advanced feature engineering (6 new features)
  3. GridSearchCV hyperparameter tuning
  4. 10-fold stratified cross-validation
  5. 5 algorithms benchmarked
  6. Soft-voting ensemble of top models
  7. Threshold optimisation (maximise F1)
  8. Full metrics report with improvement delta vs baseline
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def manual_smote(X, y, random_state=42):
    """
    Minimal SMOTE implementation (no external dependency).
    Oversamples the minority class by interpolating between neighbours.
    """
    rng = np.random.RandomState(random_state)
    X_arr = np.array(X)
    y_arr = np.array(y)

    classes, counts = np.unique(y_arr, return_counts=True)
    majority_class = classes[np.argmax(counts)]
    minority_class = classes[np.argmin(counts)]

    X_min = X_arr[y_arr == minority_class]
    n_to_generate = counts.max() - counts.min()

    synthetic = []
    for _ in range(n_to_generate):
        idx  = rng.randint(0, len(X_min))
        idx2 = rng.randint(0, len(X_min))
        lam  = rng.random()
        synthetic.append(X_min[idx] + lam * (X_min[idx2] - X_min[idx]))

    X_balanced = np.vstack([X_arr, np.array(synthetic)])
    y_balanced = np.concatenate([y_arr, [minority_class] * n_to_generate])
    # Safety: replace any NaN/Inf that crept in during interpolation
    X_balanced = np.nan_to_num(X_balanced, nan=0.0, posinf=0.0, neginf=0.0)
    return X_balanced, y_balanced


def engineer_features(df):
    """Add 6 clinically-motivated interaction features."""
    d = df.copy()
    # Insulin resistance proxy
    d['Glucose_BMI']           = d['Glucose'] * d['BMI'] / 1000
    # Metabolic age-risk
    d['Age_Glucose']           = d['Age'] * d['Glucose'] / 1000
    # Obesity flag (BMI ≥ 30)
    d['Obese']                 = (d['BMI'] >= 30).astype(int)
    # High-glucose flag (≥ 126 mg/dL → fasting diabetes threshold)
    d['HighGlucose']           = (d['Glucose'] >= 126).astype(int)
    # Combined genetic + age risk
    d['DPF_Age']               = d['DiabetesPedigreeFunction'] * d['Age']
    # Insulin sensitivity (log-transform to compress outliers)
    d['Insulin_log']           = np.log1p(d['Insulin'])
    return d


def optimise_threshold(model, X_val, y_val):
    """Find probability threshold that maximises F1 on validation data."""
    probs = model.predict_proba(X_val)[:, 1]
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.30, 0.71, 0.01):
        preds = (probs >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


# ─── Main ─────────────────────────────────────────────────────────────────────

BANNER = "=" * 72
print(BANNER)
print("  IMPROVED DIABETES PREDICTION — MODEL TRAINING")
print(BANNER)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("\n[1/7] Loading dataset …")
df = pd.read_csv('Dataset/diabetes.csv')
print(f"  ✓ {df.shape[0]} samples, {df.shape[1]} features")
print(f"  ✓ Class balance — 0: {(df.Outcome==0).sum()}  1: {(df.Outcome==1).sum()}")

# ── 2. Preprocessing ──────────────────────────────────────────────────────────
print("\n[2/7] Preprocessing …")
df_clean = df.copy()
zero_impute_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_impute_cols:
    df_clean[col] = df_clean[col].replace(0, np.nan)
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
print("  ✓ Zero-value imputation (median) applied")
df_clean = df_clean.fillna(df_clean.median(numeric_only=True))

# Feature engineering
df_feat = engineer_features(df_clean)
print(f"  ✓ Feature engineering: {df_clean.shape[1]-1} → {df_feat.shape[1]-1} features")

X = df_feat.drop('Outcome', axis=1)
y = df_feat['Outcome']
feature_names = X.columns.tolist()

# Train / validation / test split  (60 / 20 / 20)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

print(f"  ✓ Split → train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}")

# ── 3. Scaling ────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_val_sc    = scaler.transform(X_val)
X_test_sc   = scaler.transform(X_test)

# ── 4. SMOTE on training set only ────────────────────────────────────────────
print("\n[3/7] Balancing classes with SMOTE …")
X_train_bal, y_train_bal = manual_smote(X_train_sc, y_train, random_state=42)
u, c = np.unique(y_train_bal, return_counts=True)
print(f"  ✓ After SMOTE → 0: {c[0]}  1: {c[1]}  (total {len(y_train_bal)})")

# ── 5. Hyperparameter tuning with GridSearchCV ───────────────────────────────
print("\n[4/7] Hyperparameter tuning (GridSearchCV, 5-fold CV) …")
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grids = {
    'Random Forest': (
        RandomForestClassifier(random_state=42, class_weight='balanced'),
        {'n_estimators': [200, 400],
         'max_depth':     [None, 10, 20],
         'min_samples_split': [2, 5],
         'max_features': ['sqrt', 'log2']}
    ),
    'Gradient Boosting': (
        GradientBoostingClassifier(random_state=42),
        {'n_estimators': [150, 300],
         'learning_rate': [0.05, 0.1],
         'max_depth':     [3, 5],
         'subsample':     [0.8, 1.0]}
    ),
    'Logistic Regression': (
        LogisticRegression(random_state=42, max_iter=1000),
        {'C': [0.01, 0.1, 1, 10],
         'penalty': ['l1', 'l2'],
         'solver': ['liblinear']}
    ),
    'SVM': (
        SVC(probability=True, random_state=42),
        {'C': [0.1, 1, 10],
         'kernel': ['rbf', 'linear'],
         'gamma': ['scale', 'auto']}
    ),
    'KNN': (
        KNeighborsClassifier(),
        {'n_neighbors': [5, 7, 11],
         'weights': ['uniform', 'distance'],
         'metric': ['euclidean', 'manhattan']}
    ),
}

tuned = {}
for name, (estimator, grid) in param_grids.items():
    gs = GridSearchCV(estimator, grid, cv=cv5, scoring='f1',
                      n_jobs=-1, refit=True)
    gs.fit(X_train_bal, y_train_bal)
    tuned[name] = gs.best_estimator_
    print(f"  ✓ {name:22s}  best CV F1: {gs.best_score_:.4f}   params: {gs.best_params_}")

# ── 6. 10-fold cross-validation on full training set ─────────────────────────
print("\n[5/7] 10-fold stratified cross-validation …")
cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
cv_results = {}
for name, model in tuned.items():
    scores = cross_val_score(model, X_train_bal, y_train_bal,
                             cv=cv10, scoring='f1')
    cv_results[name] = scores
    print(f"  {name:22s}  F1 = {scores.mean():.4f} ± {scores.std():.4f}")

# ── 7. Ensemble voting classifier ────────────────────────────────────────────
print("\n[6/7] Building soft-voting ensemble …")
# Pick top-3 by mean CV F1
ranked = sorted(cv_results.items(), key=lambda x: x[1].mean(), reverse=True)
top3   = [(name, tuned[name]) for name, _ in ranked[:3]]
print(f"  ✓ Ensemble members: {[n for n,_ in top3]}")

ensemble = VotingClassifier(
    estimators=top3, voting='soft', weights=[3, 2, 1])
ensemble.fit(X_train_bal, y_train_bal)

# Optimise threshold on validation set
best_threshold = optimise_threshold(ensemble, X_val_sc, y_val)
print(f"  ✓ Optimal decision threshold: {best_threshold:.2f}")

# ── 8. Final evaluation on held-out test set ─────────────────────────────────
print("\n[7/7] Evaluating on test set …")

# Baseline Random Forest (original approach) for comparison
orig_cols = [c for c in feature_names if c in df_clean.columns and c != 'Outcome'][:8]
baseline_sc = StandardScaler()
X_train_base = baseline_sc.fit_transform(X_train[orig_cols])
X_test_base  = baseline_sc.transform(X_test[orig_cols])
baseline_rf = RandomForestClassifier(n_estimators=100, random_state=42)
baseline_rf.fit(X_train_base, y_train)
baseline_pred = baseline_rf.predict(X_test_base)

# Our improved model
test_probs  = ensemble.predict_proba(X_test_sc)[:, 1]
test_pred   = (test_probs >= best_threshold).astype(int)

def metrics(y_true, y_pred, probs=None):
    m = {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1':        f1_score(y_true, y_pred, zero_division=0),
    }
    if probs is not None:
        m['AUC-ROC'] = roc_auc_score(y_true, probs)
    return m

baseline_metrics = metrics(y_test, baseline_pred)
improved_metrics = metrics(y_test, test_pred, test_probs)

print(f"\n{'─'*60}")
print(f"{'Metric':<12} {'Baseline RF':>14} {'Improved':>14} {'Δ':>8}")
print(f"{'─'*60}")
for key in ['Accuracy', 'Precision', 'Recall', 'F1']:
    b = baseline_metrics[key]
    i = improved_metrics[key]
    delta = i - b
    arrow = '▲' if delta >= 0 else '▼'
    print(f"{key:<12} {b:>13.4f}  {i:>13.4f}  {arrow}{abs(delta):.4f}")
print(f"{'AUC-ROC':<12} {'—':>14} {improved_metrics['AUC-ROC']:>13.4f}")
print(f"{'─'*60}")

print(f"\nClassification Report (Improved Model):")
print(classification_report(y_test, test_pred,
      target_names=['Non-Diabetic', 'Diabetic']))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, test_pred)
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

# Feature importance from the RF member
rf_member = tuned['Random Forest']
imp_df = pd.DataFrame({'Feature': feature_names,
                        'Importance': rf_member.feature_importances_})
imp_df = imp_df.sort_values('Importance', ascending=False)
print(f"\nTop 8 Feature Importances (tuned Random Forest):")
for _, row in imp_df.head(8).iterrows():
    bar = '█' * int(row.Importance * 40)
    print(f"  {row.Feature:35s} {row.Importance:.4f}  {bar}")

# ── 9. Save artefacts ─────────────────────────────────────────────────────────
import os; os.makedirs('Model', exist_ok=True)

with open('Model/diabetes_model.pkl', 'wb') as f:
    pickle.dump(ensemble, f)
with open('Model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save threshold and feature list so app.py can use them
meta = {'threshold': best_threshold, 'features': feature_names}
with open('Model/model_meta.pkl', 'wb') as f:
    pickle.dump(meta, f)

print(f"\n{'='*72}")
print("  TRAINING COMPLETE — files saved to Model/")
print(f"    diabetes_model.pkl   (ensemble: {[n for n,_ in top3]})")
print(f"    scaler.pkl           (StandardScaler, {len(feature_names)} features)")
print(f"    model_meta.pkl       (threshold={best_threshold:.2f}, feature list)")
print(f"{'='*72}")
print("\nNext step: run  python app.py  then open http://localhost:5000")