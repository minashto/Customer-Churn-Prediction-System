# Customer Churn Prediction API

An end-to-end Machine Learning system that predicts customer churn probability and exposes it through a FastAPI microservice.

---

## Features

- Data preprocessing pipeline (scaling + encoding)
- Logistic Regression model
- Class imbalance handling
- ROC-AUC evaluation
- FastAPI REST API
- Business risk categorization (High / Medium / Low)

---

## Tech Stack

- Python
- Pandas
- Scikit-learn
- FastAPI
- Uvicorn
- Matplotlib / Seaborn

---

## Project Structure


Churn-Prediction-System/
│
├── app/
│ └── main.py
│
├── src/
│ ├── train.py
│ └── data_preprocessing.py
│
├── models/
│ └── churn_model.pkl
│
├── data/
│ └── telco.csv
│
├── requirements.txt
└── README.md

---

## How To Run This Project

# Create Virtual Environment

```bash

python -m venv venv
venv\Scripts\activate   # Windows

# Install Dependencies

pip install -r requirements.txt

# Train the model

python src/train.py

# Run the API

uvicorn app.main:app --reload

# Open in browser

http://127.0.0.1:8000/docs


---

## Sample API Request

POST `/predict`

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 75.35,
  "TotalCharges": 900.5
}

# Sample response

{
  "churn_prediction": 1,
  "churn_probability": 0.879,
  "risk_level": "High"
}

---

## Business Value

This system helps businesses:

- Identify high-risk customers before they churn
- Prioritize retention campaigns
- Reduce revenue loss
- Make data-driven customer retention decisions
- Integrate churn intelligence into CRM systems

The risk-level classification (Low / Medium / High) makes predictions actionable for non-technical stakeholders.

---

## Future Improvements

- Deploy to cloud (AWS / Azure / GCP)
- Add model monitoring & drift detection
- Implement SHAP explainability
- Add authentication to API
- Build frontend dashboard for business users
- Automate training pipeline