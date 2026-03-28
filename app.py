"""
Diabetes Prediction Flask Web Application (Improved)
======================================================
Loads the improved ensemble model, applies feature engineering,
and uses the optimised decision threshold saved during training.
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os

app = Flask(__name__)

MODEL_PATH = 'Model/diabetes_model.pkl'
SCALER_PATH = 'Model/scaler.pkl'
META_PATH   = 'Model/model_meta.pkl'

model = scaler = meta = None

def engineer_features(arr):
    """
    Mirror of the training feature engineering.
    arr: 1-D numpy array [Pregnancies, Glucose, BloodPressure,
         SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]
    Returns a 14-element array (8 original + 6 engineered).
    """
    (pregnancies, glucose, bp, skin, insulin,
     bmi, dpf, age) = arr

    glucose_bmi  = glucose * bmi / 1000
    age_glucose  = age * glucose / 1000
    obese        = 1 if bmi >= 30 else 0
    high_glucose = 1 if glucose >= 126 else 0
    dpf_age      = dpf * age
    insulin_log  = np.log1p(insulin)

    return np.array([
        pregnancies, glucose, bp, skin, insulin, bmi, dpf, age,
        glucose_bmi, age_glucose, obese, high_glucose, dpf_age, insulin_log
    ])


def load_artifacts():
    global model, scaler, meta
    try:
        with open(MODEL_PATH, 'rb') as f: model  = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
        with open(META_PATH,   'rb') as f: meta   = pickle.load(f)
        print("✓ Model, scaler and meta loaded")
        return True
    except FileNotFoundError:
        print("ERROR: Run train_model_improved.py first.")
        return False
    except Exception as e:
        print(f"ERROR: {e}")
        return False


def validate_input(data):
    validations = {
        'pregnancies':    (0,  20,  "Pregnancies must be 0–20"),
        'glucose':        (0,  300, "Glucose must be 0–300 mg/dL"),
        'blood_pressure': (0,  200, "Blood pressure must be 0–200 mm Hg"),
        'skin_thickness': (0,  100, "Skin thickness must be 0–100 mm"),
        'insulin':        (0,  900, "Insulin must be 0–900 µU/ml"),
        'bmi':            (0,  70,  "BMI must be 0–70"),
        'dpf':            (0,  3,   "Diabetes Pedigree Function must be 0–3"),
        'age':            (1,  120, "Age must be 1–120"),
    }
    for field, (lo, hi, msg) in validations.items():
        try:
            v = float(data.get(field, ''))
            if v < lo or v > hi:
                return False, msg
        except (ValueError, TypeError):
            return False, f"Invalid value for {field.replace('_', ' ').title()}"
    return True, ""


def make_prediction(raw_values):
    """raw_values: list/array of 8 original features in standard order."""
    engineered  = engineer_features(np.array(raw_values))
    scaled      = scaler.transform(engineered.reshape(1, -1))
    prob_pos    = model.predict_proba(scaled)[0][1]
    threshold   = meta.get('threshold', 0.5)
    prediction  = int(prob_pos >= threshold)
    confidence  = round(prob_pos * 100 if prediction == 1
                        else (1 - prob_pos) * 100, 2)
    return prediction, confidence, round(prob_pos * 100, 2)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {k: request.form.get(k) for k in
                ['pregnancies','glucose','blood_pressure','skin_thickness',
                 'insulin','bmi','dpf','age']}
        is_valid, err = validate_input(data)
        if not is_valid:
            return render_template('index.html', error=err)

        raw = [float(data[k]) for k in
               ['pregnancies','glucose','blood_pressure','skin_thickness',
                'insulin','bmi','dpf','age']]

        prediction, confidence, prob_diabetic = make_prediction(raw)

        result = {
            'prediction':    prediction,
            'confidence':    confidence,
            'prob_diabetic': prob_diabetic,
            'input_data': {
                'Pregnancies':                data['pregnancies'],
                'Glucose':                    data['glucose'],
                'Blood Pressure':             data['blood_pressure'],
                'Skin Thickness':             data['skin_thickness'],
                'Insulin':                    data['insulin'],
                'BMI':                        data['bmi'],
                'Diabetes Pedigree Function': data['dpf'],
                'Age':                        data['age'],
            }
        }
        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('index.html', error=str(e))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        is_valid, err = validate_input(data)
        if not is_valid:
            return jsonify({'error': err}), 400

        raw = [float(data[k]) for k in
               ['pregnancies','glucose','blood_pressure','skin_thickness',
                'insulin','bmi','dpf','age']]

        prediction, confidence, prob_diabetic = make_prediction(raw)

        return jsonify({
            'prediction':       prediction,
            'prediction_text':  'Diabetic' if prediction else 'Not Diabetic',
            'confidence':       confidence,
            'probabilities': {
                'not_diabetic': round(100 - prob_diabetic, 2),
                'diabetic':     prob_diabetic,
            }
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.errorhandler(404)
def not_found(e):
    return render_template('index.html', error="Page not found"), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('index.html', error="Internal server error"), 500


if __name__ == '__main__':
    print("=" * 60)
    print("DIABETES PREDICTION WEB APPLICATION (Improved Model)")
    print("=" * 60)
    if load_artifacts():
        print(f"\n✓ Decision threshold: {meta['threshold']:.2f}")
        print(f"✓ Features: {len(meta['features'])} (8 original + 6 engineered)")
        print("\nStarting Flask at http://localhost:5000")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("✗ Artifacts missing — run train_model_improved.py first.")