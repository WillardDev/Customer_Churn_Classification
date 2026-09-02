# Telco Customer Churn — Logistic Regression vs KNN

A simple classification project that predicts whether a Telco customer will churn, comparing **Logistic Regression** and **K-Nearest Neighbors (KNN)**.

## Overview

The goal is to predict the binary `Churn` target (Yes/No) using customer demographics, account information, and service usage data. Two models are trained and compared with minimal preprocessing.

## Dataset

- **Source:** `data/Customer_Churn.csv`
- **Rows:** 7,043 customers
- **Features:** 21 columns including demographics (gender, SeniorCitizen, Partner, Dependents), account info (tenure, Contract, PaymentMethod, MonthlyCharges, TotalCharges), and services (PhoneService, InternetService, StreamingTV, etc.)

## Preprocessing

- Converted `TotalCharges` to numeric and filled missing values with the median
- Dropped `customerID` (not predictive)
- Label-encoded all categorical columns
- Standardized features with `StandardScaler` (required for both Logistic Regression and KNN)

## Results

| Model                | Accuracy |
|----------------------|----------|
| Logistic Regression  | ~80%     |
| KNN (k=5)           | ~74%     |

Logistic Regression outperforms KNN on this dataset, particularly in recall for the Churn class — which matters more in practice since missing a churner is costlier than a false alarm.

## How to Run

```bash
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook telco_churn_logreg_vs_knn.ipynb
```

## Dependencies

- pandas
- scikit-learn
- matplotlib
- seaborn
