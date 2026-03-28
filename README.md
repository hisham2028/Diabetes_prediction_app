# 🏥 Diabetes Prediction [END-TO-END ML Project]

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end machine learning web application that predicts diabetes risk using the Pima Indians Diabetes Dataset. Built with Flask, scikit-learn, and Bootstrap 5.

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Model Performance](#-model-performance) • [Project Structure](#-project-structure)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Dataset](#-dataset)
- [Model Performance](#-model-performance)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Technology Stack](#-technology-stack)
- [Screenshots](#-screenshots)
- [API Documentation](#-api-documentation)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

This project implements a complete machine learning pipeline for diabetes prediction, from data exploration to model deployment. The application uses a **Random Forest Classifier** trained on health metrics to predict whether a patient is at risk of diabetes.

**Key Highlights:**
- ✅ **81% Accuracy** on test data
- 🔬 Comprehensive EDA with visualizations
- 🤖 6 ML algorithms compared
- 🌐 Clean, responsive web interface
- 📊 Real-time predictions with confidence scores
- 🔒 Input validation and error handling

---

## ✨ Features

### Machine Learning
- **Multiple Algorithm Comparison**: Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting
- **Feature Engineering**: Zero value imputation, standardization
- **Model Persistence**: Saved models using pickle for production use
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score

### Web Application
- **Responsive UI**: Bootstrap 5 design that works on all devices
- **Real-time Predictions**: Instant diabetes risk assessment
- **Confidence Scores**: Probability-based prediction confidence
- **Input Validation**: Range checking and error handling
- **Sample Data**: Quick testing with pre-filled data
- **Print Functionality**: Print-friendly result pages

---

## 📊 Dataset

**Pima Indians Diabetes Dataset**

- **Source**: [UCI Machine Learning Repository](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Samples**: 768 patients
- **Features**: 8 numeric health metrics
- **Target**: Binary classification (0 = Non-Diabetic, 1 = Diabetic)

### Features Description

| Feature | Description | Normal Range |
|---------|-------------|--------------|
| **Pregnancies** | Number of times pregnant | 0-17 |
| **Glucose** | Plasma glucose concentration (mg/dL) | 70-140 |
| **BloodPressure** | Diastolic blood pressure (mm Hg) | 60-80 |
| **SkinThickness** | Triceps skin fold thickness (mm) | 10-50 |
| **Insulin** | 2-Hour serum insulin (µU/ml) | 16-166 |
| **BMI** | Body mass index (weight/height²) | 18.5-24.9 |
| **DiabetesPedigreeFunction** | Family history score | 0.08-2.42 |
| **Age** | Age in years | 21-81 |

### Data Distribution

- **Non-Diabetic (0)**: 500 samples (65%)
- **Diabetic (1)**: 268 samples (35%)

---

## 🎯 Model Performance

### Algorithm Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** ⭐ | **81.17%** | **0.7619** | **0.6400** | **0.6957** |
| Gradient Boosting | 78.57% | 0.6957 | 0.6400 | 0.6667 |
| Logistic Regression | 77.92% | 0.7045 | 0.6200 | 0.6596 |
| SVM | 77.27% | 0.6792 | 0.7200 | 0.6991 |
| KNN | 76.62% | 0.6667 | 0.6400 | 0.6531 |
| Decision Tree | 73.38% | 0.6190 | 0.5200 | 0.5652 |

### Final Model: Random Forest
- **Training Accuracy**: ~85%
- **Test Accuracy**: ~81%
- **Most Important Features**: Glucose, BMI, Age

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Step-by-Step Setup

1. **Clone the Repository**
```bash
git clone https://github.com/yourusername/diabetes-prediction.git
cd diabetes-prediction
```

2. **Create Virtual Environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

4. **Train the Model**
```bash
# Open and run the Jupyter notebook
jupyter notebook notebooks/diabetes_prediction.ipynb

# Run all cells to:
# - Perform EDA
# - Train models
# - Save model and scaler
```

5. **Run the Flask Application**
```bash
python app.py
```

6. **Access the Application**
```
Open your browser and navigate to:
http://localhost:5000
```

---

## 💻 Usage

### Web Interface

1. **Navigate to Home Page**: Open `http://localhost:5000`
2. **Enter Patient Data**: Fill in all 8 health metrics
3. **Click Predict**: Submit the form to get prediction
4. **View Results**: See prediction with confidence score

### Quick Test
Click the "Fill with Sample Data" button to populate the form with test values.

### API Usage

**Endpoint**: `POST /api/predict`

**Request Body** (JSON):
```json
{
  "pregnancies": 6,
  "glucose": 148,
  "blood_pressure": 72,
  "skin_thickness": 35,
  "insulin": 79,
  "bmi": 33.6,
  "dpf": 0.627,
  "age": 50
}
```

**Response** (JSON):
```json
{
  "prediction": 1,
  "prediction_text": "Diabetic",
  "confidence": 85.34,
  "probabilities": {
    "not_diabetic": 14.66,
    "diabetic": 85.34
  }
}
```

**Example using cURL**:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pregnancies": 6,
    "glucose": 148,
    "blood_pressure": 72,
    "skin_thickness": 35,
    "insulin": 79,
    "bmi": 33.6,
    "dpf": 0.627,
    "age": 50
  }'
```

---

## 📁 Project Structure

```
diabetes_prediction/
│
├── Dataset/
│   └── diabetes.csv                 # Pima Indians Diabetes Dataset
│
├── Model/
│   ├── diabetes_model.pkl           # Trained Random Forest model
│   ├── scaler.pkl                   # StandardScaler for feature scaling
│   ├── accuracy_comparison.png      # Model comparison chart
│   ├── confusion_matrix.png         # Confusion matrix visualization
│   ├── feature_importance.png       # Feature importance plot
│   └── model_comparison.png         # Comprehensive model metrics
│
├── notebooks/
│   └── diabetes_prediction.ipynb    # Complete ML workflow notebook
│
├── static/
│   └── css/
│       └── style.css                # Custom CSS styling
│
├── templates/
│   ├── index.html                   # Home page with input form
│   └── result.html                  # Results display page
│
├── app.py                           # Flask application
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

---

## 🛠️ Technology Stack

### Backend
- **Python 3.8+**: Core programming language
- **Flask 3.0.0**: Web framework
- **scikit-learn 1.3.2**: Machine learning library
- **pandas 2.1.3**: Data manipulation
- **NumPy 1.26.2**: Numerical computing

### Frontend
- **Bootstrap 5.3**: Responsive UI framework
- **Font Awesome 6.4**: Icons
- **Custom CSS**: Medical-themed styling

### Machine Learning
- **Random Forest**: Final prediction model
- **StandardScaler**: Feature normalization
- **Train-Test Split**: 80-20 ratio with stratification

### Visualization
- **Matplotlib 3.8.2**: Static plots
- **Seaborn 0.13.0**: Statistical visualizations

### Development
- **Jupyter Notebook**: Interactive development
- **pickle**: Model serialization

---

## 📸 Screenshots

### Home Page
![Home Page](https://via.placeholder.com/800x500/667eea/ffffff?text=Diabetes+Risk+Predictor+Home)

*Clean, medical-themed interface with input form for patient data*

### Prediction Result - Non-Diabetic
![Non-Diabetic Result](https://via.placeholder.com/800x500/27AE60/ffffff?text=No+Diabetes+Detected)

*Green success message with confidence score and input summary*

### Prediction Result - Diabetic
![Diabetic Result](https://via.placeholder.com/800x500/E74C3C/ffffff?text=Diabetic+Risk+Detected)

*Red warning message with confidence score and recommendations*

### Model Performance Dashboard
![Model Comparison](https://via.placeholder.com/800x500/4A90E2/ffffff?text=Model+Performance+Metrics)

*Comprehensive comparison of all 6 algorithms*

---

## 📖 API Documentation

### Endpoints

#### `GET /`
Returns the home page with input form.

#### `POST /predict`
Submits patient data for prediction (form data).

**Returns**: HTML result page

#### `POST /api/predict`
API endpoint for programmatic predictions (JSON).

**Returns**: JSON response with prediction

### Error Handling

| Status Code | Description |
|-------------|-------------|
| 200 | Success |
| 400 | Bad Request - Invalid input data |
| 404 | Not Found - Invalid endpoint |
| 500 | Internal Server Error |

---

## 🔬 Model Training Details

### Preprocessing Steps
1. **Missing Value Handling**: Replace biologically impossible zeros with median values
2. **Feature Scaling**: StandardScaler normalization
3. **Train-Test Split**: 80-20 ratio with stratification

### Training Configuration
- **Random State**: 42 (for reproducibility)
- **Cross-Validation**: Stratified split to maintain class distribution
- **Hyperparameters**: Default scikit-learn settings for all models

### Evaluation Metrics
- **Accuracy**: Overall correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## ⚠️ Disclaimer

**This application is for educational and research purposes only.**

- Not a substitute for professional medical diagnosis
- Should not be used to make healthcare decisions
- Always consult qualified healthcare providers
- Predictions are based on limited features and historical data

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Dataset**: UCI Machine Learning Repository
- **Inspiration**: Pima Indians Diabetes research
- **Tools**: scikit-learn, Flask, Bootstrap

---

## 📞 Contact

**Project Maintainer**: Your Name

- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)

---

## 🌟 Support

If you find this project useful, please consider:

- ⭐ Starring the repository
- 🐛 Reporting bugs
- 💡 Suggesting new features
- 📖 Improving documentation

---

<div align="center">

**Made with ❤️ for healthcare and machine learning**

[Back to Top](#-diabetes-prediction-end-to-end-ml-project)

</div>
