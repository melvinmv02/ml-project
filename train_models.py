"""
train_models.py - ML Prediction Models Training Script
Trains all 6 machine learning models using CSV data or synthetic fallbacks.
Saves .pkl files in the models/ directory.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

# Force UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def find_csv(filename):
    """Search for CSV in common locations."""
    search_paths = [
        os.path.join(os.path.dirname(__file__), "..", filename),
        os.path.join(os.path.dirname(__file__), filename),
        os.path.join("c:\\Users\\mvc\\Desktop\\Machine Learning", filename),
    ]
    for p in search_paths:
        if os.path.exists(p):
            return p
    return None

# ─────────────────────────────────────────────────────────────────────────────
# 1. Simple Linear Regression — Age -> Insurance Premium
# ─────────────────────────────────────────────────────────────────────────────
def train_slr():
    print("Training SLR (Simple Linear Regression: Age -> Insurance Premium)...")
    csv_path = find_csv("simplelinearregression.csv")
    if csv_path:
        data = pd.read_csv(csv_path, on_bad_lines="skip")
        age_col = next((c for c in data.columns if "age" in c.lower()), data.columns[0])
        prem_col = next((c for c in data.columns if "premium" in c.lower() or "charge" in c.lower()), data.columns[-1])
        X, y = data[[age_col]].values, data[prem_col].values
    else:
        print("  [WARN] SLR CSV not found. Using synthetic data.")
        X = np.array([[18], [22], [25], [30], [35], [40], [45], [50], [55], [60]])
        y = np.array([10000, 15000, 18000, 22000, 28000, 35000, 42000, 50000, 60000, 72000])

    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, os.path.join(MODELS_DIR, "slr_model.pkl"))
    print(f"  [OK] SLR saved. Sample prediction (age=25): {model.predict([[25]])[0]:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Logistic Regression — Diabetes Prediction
# ─────────────────────────────────────────────────────────────────────────────
def train_llr():
    print("Training LLR (Logistic Regression: Diabetes Prediction)...")
    csv_path = find_csv("diabetes.csv")
    if csv_path:
        data = pd.read_csv(csv_path)
        outcome_col = next((c for c in data.columns if "outcome" in c.lower()), data.columns[-1])
        X = data.drop(columns=[outcome_col]).values
        y = data[outcome_col].values
        feature_names = list(data.drop(columns=[outcome_col]).columns)
    else:
        print("  [WARN] Diabetes CSV not found. Generating realistic synthetic Pima data.")
        feature_names = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
        rng = np.random.default_rng(42)
        num_samples = 200
        
        # Real-world-like distributions
        pregnancies = rng.integers(0, 10, num_samples)
        glucose = rng.normal(120, 30, num_samples)
        bp = rng.normal(70, 10, num_samples)
        skin = rng.normal(20, 10, num_samples)
        insulin = rng.normal(80, 50, num_samples)
        bmi = rng.normal(30, 6, num_samples)
        dpf = rng.uniform(0.1, 1.5, num_samples)
        age = rng.normal(33, 11, num_samples)
        
        X = np.column_stack([pregnancies, glucose, bp, skin, insulin, bmi, dpf, age])
        # Outcome logic: mostly glucose, bmi, and age
        y = (0.05 * glucose + 0.1 * bmi + 0.02 * age + rng.normal(0, 2, num_samples) > 11).astype(int)

    pipeline = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
    pipeline.fit(X, y)
    joblib.dump({"pipeline": pipeline, "feature_names": feature_names}, os.path.join(MODELS_DIR, "llr_model.pkl"))
    print(f"  [OK] LLR saved. Features: {len(feature_names)}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. K-Nearest Neighbors — Heart Disease Prediction
# ─────────────────────────────────────────────────────────────────────────────
def train_knn():
    print("Training KNN (K-Nearest Neighbors: Heart Disease)...")
    csv_path = find_csv("heart.csv")
    if csv_path:
        data = pd.read_csv(csv_path)
        target_col = next((c for c in data.columns if "target" in c.lower() or "output" in c.lower()), data.columns[-1])
        X, y = data.drop(columns=[target_col]).values, data[target_col].values
        feature_names = list(data.drop(columns=[target_col]).columns)
    else:
        print("  [WARN] Heart CSV not found. Generating realistic synthetic heart data.")
        feature_names = ['age', 'sex', 'cp', 'trtbps', 'chol', 'fbs', 'restecg', 'thalachh', 'exng', 'oldpeak', 'slp', 'caa', 'thall']
        rng = np.random.default_rng(42)
        num_samples = 200
        
        # Realistic ranges
        X = np.column_stack([
            rng.normal(54, 9, num_samples),   # age
            rng.integers(0, 2, num_samples),  # sex
            rng.integers(0, 4, num_samples),  # cp
            rng.normal(130, 20, num_samples), # trtbps
            rng.normal(240, 50, num_samples), # chol
            rng.integers(0, 2, num_samples),  # fbs
            rng.integers(0, 3, num_samples),  # restecg
            rng.normal(150, 20, num_samples), # thalachh
            rng.integers(0, 2, num_samples),  # exng
            rng.uniform(0, 4, num_samples),   # oldpeak
            rng.integers(0, 3, num_samples),  # slp
            rng.integers(0, 4, num_samples),  # caa
            rng.integers(0, 4, num_samples)   # thall
        ])
        y = (X[:, 0] > 55).astype(int) # Dummy outcome based on age

    pipeline = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))])
    pipeline.fit(X, y)
    joblib.dump({"pipeline": pipeline, "feature_names": feature_names}, os.path.join(MODELS_DIR, "knn_model.pkl"))
    print(f"  [OK] KNN saved. Features: {len(feature_names)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Support Vector Machine — Cancer Diagnosis
# ─────────────────────────────────────────────────────────────────────────────
def train_svm():
    print("Training SVM (Support Vector Machine: Cancer Diagnosis)...")
    csv_path = find_csv("Cancer_Data.csv")
    if csv_path:
        data = pd.read_csv(csv_path).drop(columns=[c for c in ["id", "Unnamed: 32"]], errors="ignore")
        diag_col = next((c for c in data.columns if "diag" in c.lower()), data.columns[0])
        le = LabelEncoder()
        data[diag_col] = le.fit_transform(data[diag_col])
        X = data[['radius_mean', 'texture_mean']].values # Stick to web form features
        y = data[diag_col].values
        feature_names = ['radius_mean', 'texture_mean']
    else:
        print("  [WARN] Cancer CSV not found. Generating synthetic cancer data (Radius/Texture).")
        feature_names = ['radius_mean', 'texture_mean']
        le = LabelEncoder()
        le.fit(['B', 'M'])
        rng = np.random.default_rng(42)
        X = rng.uniform(10, 25, (100, 2))
        y = (X[:, 0] > 15).astype(int)

    pipeline = Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", probability=True))])
    pipeline.fit(X, y)
    joblib.dump({"pipeline": pipeline, "feature_names": feature_names, "label_encoder": le}, os.path.join(MODELS_DIR, "svm_model.pkl"))
    print(f"  [OK] SVM saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Multiple Linear Regression — Insurance Charges
# ─────────────────────────────────────────────────────────────────────────────
def train_mlr():
    print("Training MLR (Multiple Linear Regression: Insurance Charges)...")
    csv_path = find_csv("insurance.csv")
    if csv_path:
        data = pd.read_csv(csv_path)
        data = pd.get_dummies(data, columns=["sex", "smoker", "region"])
        target_col = next((c for c in data.columns if "charge" in c.lower()), data.columns[-1])
        X = data.drop(columns=[target_col])
        y = data[target_col].values
        feature_names = list(X.columns)
    else:
        print("  [WARN] Insurance CSV not found. Generating synthetic charge data.")
        feature_names = ['age', 'bmi', 'children', 'sex_male', 'sex_female', 'smoker_yes', 'smoker_no', 'region_northeast', 'region_northwest', 'region_southeast', 'region_southwest']
        rng = np.random.default_rng(42)
        data = pd.DataFrame(rng.standard_normal((100, 11)), columns=feature_names)
        data['age'] = rng.uniform(18, 64, 100)
        data['bmi'] = rng.uniform(18, 40, 100)
        # Simple linear combo for charges
        y = 250 * data['age'] + 400 * data['bmi'] + 5000 * rng.uniform(0, 1, 100)
        X = data.values

    model = LinearRegression()
    model.fit(X, y)
    joblib.dump({"model": model, "feature_names": feature_names}, os.path.join(MODELS_DIR, "mlr_model.pkl"))
    print(f"  [OK] MLR saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Polynomial Regression — Ice Cream Revenue Predictor
# ─────────────────────────────────────────────────────────────────────────────
def train_plr():
    print("Training PLR (Polynomial Regression: Ice Cream Revenue)...")
    candidates = ["Ice Cream Sales - temperatures.csv", "Ice Cream Sales.csv", "icecream.csv"]
    csv_path = None
    for c in candidates:
        csv_path = find_csv(c)
        if csv_path: break
    
    if csv_path:
        data = pd.read_csv(csv_path)
        temp_col, profit_col = data.columns[0], data.columns[1]
        X, y = data[[temp_col]].values, data[profit_col].values
    else:
        print("  [WARN] Ice Cream CSV not found. Using quadratic synthetic data.")
        X = np.linspace(20, 45, 100).reshape(-1, 1)
        y = 0.5 * X**2 - 10 * X + 100 + np.random.normal(0, 10, X.shape)

    pipeline = Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("model", LinearRegression())])
    pipeline.fit(X, y)
    joblib.dump({"pipeline": pipeline}, os.path.join(MODELS_DIR, "plr_model.pkl"))
    print(f"  [OK] PLR saved.")

if __name__ == "__main__":
    print("=" * 60)
    print("  ML Prediction Models - Training Script (with fallbacks)")
    print("=" * 60)
    for fn in [train_slr, train_llr, train_knn, train_svm, train_mlr, train_plr]:
        try: fn()
        except Exception as e: print(f"  [FAIL] ERROR in {fn.__name__}: {e}")
    print("=" * 60 + "\nExecution complete. Check models/ directory for .pkl files.")
