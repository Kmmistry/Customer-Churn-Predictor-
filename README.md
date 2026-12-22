# Telco Customer Churn Predictor

An end-to-end machine learning web app that predicts whether a telecom subscriber is likely to cancel their service, built with **scikit-learn** and **Streamlit**.

## Features
- End-to-end `scikit-learn` preprocessing pipeline (`StandardScaler` + `OneHotEncoder`).
- Compares **Logistic Regression** and **Random Forest** using ROC-AUC and class-balanced training.
- Interactive **Streamlit** dashboard for real-time churn probability predictions.

## Setup & Usage
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the Telco Customer Churn CSV from Kaggle and place it in:
#    data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 3. Train and save the best model
python train.py

# 4. Launch the web app
streamlit run app.py

![Alt text describing the image](C:\Users\vishw\telco-churn-predictor\1.png)
![Alt text describing the image](C:\Users\vishw\telco-churn-predictor\2.png)