# 🤖 Machine Learning Prediction Project

A Flask-based Machine Learning web application that provides prediction services using **six different machine learning models**. The application provides a web interface and REST API endpoints for making predictions.

## 📌 Project Overview

This project demonstrates the implementation and integration of multiple machine learning algorithms into a single Flask web application.

The Flask backend loads pre-trained machine learning models from the `models` directory and provides separate prediction endpoints for each model.

The application currently supports:

1. **SLR** – Insurance Premium Prediction from Age
2. **LLR** – Diabetes Prediction
3. **KNN** – Heart Disease Prediction
4. **SVM** – Cancer Diagnosis
5. **MLR** – Insurance Charges Prediction
6. **PLR** – Revenue Prediction from Temperature

The project uses **Python, Flask, NumPy, Pandas, Scikit-learn, Joblib, and Flask-CORS**.

---

## 🎯 Project Objectives

* Implement multiple machine learning models.
* Integrate trained ML models into a Flask backend.
* Provide prediction functionality through REST API endpoints.
* Create a web-based interface for interacting with the models.
* Demonstrate how machine learning models can be deployed as a web application.

---

## 🧠 Machine Learning Models

| Model | Application                           |
| ----- | ------------------------------------- |
| SLR   | Insurance Premium Prediction from Age |
| LLR   | Diabetes Prediction                   |
| KNN   | Heart Disease Prediction              |
| SVM   | Cancer Diagnosis                      |
| MLR   | Insurance Charges Prediction          |
| PLR   | Revenue Prediction from Temperature   |

---

## 🛠️ Technologies Used

* **Python**
* **Flask**
* **Flask-CORS**
* **NumPy**
* **Pandas**
* **Scikit-learn**
* **Joblib**
* **HTML/CSS/JavaScript**
* **Git & GitHub**

---

## 📂 Project Structure

```text
ml-project/
│
├── models/
│   ├── slr_model.pkl
│   ├── llr_model.pkl
│   ├── knn_model.pkl
│   ├── svm_model.pkl
│   ├── mlr_model.pkl
│   └── plr_model.pkl
│
├── static/
│   └── CSS, JavaScript and other static files
│
├── templates/
│   └── HTML templates
│
├── app.py
├── train_models.py
├── requirements.txt
└── README.md
```

### Important Files

**`app.py`**
The main Flask application. It loads the trained models and provides the prediction API endpoints.

**`train_models.py`**
Script used for training/generating the machine learning models.

**`models/`**
Contains the pre-trained `.pkl` model files used by the Flask application.

**`templates/`**
Contains the HTML files used for the web interface.

**`static/`**
Contains static resources such as CSS and JavaScript files.

**`requirements.txt`**
Contains the Python packages required to run the project.

---

# 💻 Requirements

Before running this project, install:

* Windows
* Python 3.x
* Visual Studio Code
* Git
* A web browser

The project dependencies are provided in:

```text
requirements.txt
```

---

# 🚀 How to Download the Project

## Method 1 — Clone using Git

Open **VS Code** or **Command Prompt/PowerShell**.

Navigate to the folder where you want to store the project.

For example:

```powershell
cd D:\
```

Clone the repository:

```bash
git clone https://github.com/melvinmv02/ML-Prediction-Suite.git
```

Move into the project folder:

```bash
cd ML-Prediction-Suite
```

Open the project in VS Code:

```bash
code .
```

---

# 🐍 Setting Up the Virtual Environment

It is recommended to use a Python virtual environment.

Inside the project folder, run:

```bash
python -m venv venv
```

This creates a virtual environment named:

```text
venv/
```

---

## Activating the Virtual Environment

### Windows PowerShell

If PowerShell allows script execution, run:

```powershell
venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, you can use Command Prompt instead.

### Windows Command Prompt

Open a Command Prompt terminal and run:

```cmd
venv\Scripts\activate
```

After successful activation, the terminal should show:

```text
(venv)
```

For example:

```text
(venv) D:\ML-Prediction-Suite>
```

---

# 📦 Installing Dependencies

Once the virtual environment is activated, install all required packages using:

```bash
pip install -r requirements.txt
```

This installs the dependencies required by the project, including the packages used by the Flask application and machine learning models.

---

# 🤖 Running the Application

After installing the dependencies, make sure the trained model files are available inside:

```text
models/
```

The Flask application expects the following model files:

```text
slr_model.pkl
llr_model.pkl
knn_model.pkl
svm_model.pkl
mlr_model.pkl
plr_model.pkl
```

Then run:

```bash
python app.py
```

You should see a message similar to:

```text
Starting ML Prediction API on http://localhost:5000
```

The Flask development server will start on port `5000`.

---

# 🌐 Opening the Application

Open a web browser and go to:

```text
http://localhost:5000
```

The application's web interface should load.

Keep the terminal running while using the application.

To stop the Flask server, press:

```text
Ctrl + C
```

---

# 🔌 API Endpoints

The Flask application provides prediction endpoints for the six models.

| Endpoint           | Method | Purpose                      |
| ------------------ | ------ | ---------------------------- |
| `/api/predict/slr` | POST   | Insurance Premium Prediction |
| `/api/predict/llr` | POST   | Diabetes Prediction          |
| `/api/predict/knn` | POST   | Heart Disease Prediction     |
| `/api/predict/svm` | POST   | Cancer Diagnosis             |
| `/api/predict/mlr` | POST   | Insurance Charges Prediction |
| `/api/predict/plr` | POST   | Revenue Prediction           |

The application also provides a feature endpoint:

```text
/api/features/<model_name>
```

which can be used to retrieve stored feature names for supported models.

---

# 🔄 How the Application Works

```text
User
  │
  ▼
Web Interface
  │
  ▼
Flask Application
  │
  ├── SLR Model
  ├── LLR Model
  ├── KNN Model
  ├── SVM Model
  ├── MLR Model
  └── PLR Model
  │
  ▼
Prediction
  │
  ▼
Result displayed to the user
```

The Flask backend receives input data from the frontend, loads the corresponding pre-trained model, performs the prediction, and returns the result to the frontend.

---

# 📊 Prediction Features

### 1. SLR — Insurance Premium

Predicts an estimated insurance premium based on the applicant's age.

### 2. LLR — Diabetes Prediction

Predicts whether the provided information indicates a diabetic or non-diabetic result.

### 3. KNN — Heart Disease Prediction

Predicts whether heart disease is detected based on the provided features.

### 4. SVM — Cancer Diagnosis

Uses the trained SVM model to classify the result as:

* Malignant (Cancerous)
* Benign (Non-Cancerous)

### 5. MLR — Insurance Charges

Predicts estimated insurance charges using multiple input features such as:

* Age
* BMI
* Children
* Sex
* Smoker
* Region

### 6. PLR — Revenue Prediction

Predicts estimated revenue based on temperature.

---

# ⚠️ Troubleshooting

### `ModuleNotFoundError`

Make sure the virtual environment is activated and run:

```bash
pip install -r requirements.txt
```

### Model file not found

Make sure the required `.pkl` files exist inside:

```text
models/
```

If the trained models need to be regenerated, run:

```bash
python train_models.py
```

Only run the training script if the required model files are missing or need to be regenerated.

### Port 5000 is already in use

Stop the application currently using port 5000 or modify the port in `app.py`.

---

# 🔐 Important Notes

This project is intended for educational and demonstration purposes.

The machine learning predictions should not be treated as professional medical, financial, or other real-world decisions without appropriate validation.

Do not add passwords, API keys, authentication tokens, or other sensitive information to this repository.

---

# 👨‍💻 Author

**Melvin Mathew**

GitHub: [@melvinmv02](https://github.com/melvinmv02)

---

# ⭐ Getting Started — Quick Guide

For someone who wants to run this project on their computer:

```bash
# 1. Clone the repository
git clone https://github.com/melvinmv02/ML-Prediction-Suite.git

# 2. Enter the project
cd ML-Prediction-Suite

# 3. Create virtual environment
python -m venv venv

# 4. Activate virtual environment
venv\Scripts\activate

# 5. Install dependencies
pip install -r requirements.txt

# 6. Run the application
python app.py
```

Then open:

```text
http://localhost:5000
```

🎉 **The Machine Learning Prediction application is now running locally.**
