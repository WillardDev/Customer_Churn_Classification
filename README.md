# Telco Customer Churn — Logistic Regression vs KNN

A simple classification project that predicts whether a Telco customer will churn. The notebook follows the machine learning lifecycle end to end: problem scoping, data collection, EDA, preprocessing and feature engineering, model selection and training, evaluation and tuning, error analysis, error reduction, model explainability, deployment, and monitoring and retraining.

## Overview

The goal is to predict the binary `Churn` target (Yes/No) from customer demographics, account information, and service usage. Logistic Regression and KNN are compared first. The better model is then improved with class weighting and a cost-sensitive decision threshold. Recall on churners is the main metric because a missed churner is treated as 5 times more expensive than a false alarm.

## Dataset

- **Source:** `data/Customer_Churn.csv`
- **Raw rows:** 7,043 customers, 21 columns
- **After cleaning:** 7,021 customers (22 exact duplicates removed)
- **Target:** 5,164 No (73.6%) and 1,857 Yes (26.4%)
- **Features:** demographics (gender, SeniorCitizen, Partner, Dependents), account info (tenure, Contract, PaymentMethod, MonthlyCharges, TotalCharges), and services (PhoneService, InternetService, StreamingTV, etc.)

## Preprocessing

- Converted `TotalCharges` to numeric and filled 11 blank values with the median
- Dropped `customerID` and removed 22 exact duplicate rows
- Added two features: `NumServices` (count of active add-on services) and `IsNewCustomer` (tenure <= 6 months)
- One-hot encoded categorical columns
- Stratified 80/20 train/test split
- Standardized features with `StandardScaler`, fitted on the training set only

## Results

Test set: 1,405 customers.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (threshold 0.50) | 0.799 | 0.657 | 0.505 | 0.571 | 0.843 |
| KNN, k=31 (threshold 0.50) | 0.794 | 0.634 | 0.527 | 0.576 | 0.825 |
| Balanced Logistic Regression + cost threshold (0.37) | 0.685 | 0.452 | 0.887 | 0.599 | 0.842 |

The final model catches 330 of 372 churners (42 missed) but flags 400 non-churners. That is the trade-off of a recall-first operating point based on the 5:1 cost assumption. If retention offers are expensive, raise the threshold and accept lower recall.

## Key Findings

- Errors are concentrated in month-to-month contracts, fiber-optic customers, electronic-check users, and the first six months of tenure.
- The strongest churn signals are tenure, fiber-optic internet, contract type, monthly charges, and new-customer status.
- Logistic Regression ranks customers better than KNN (ROC-AUC 0.843 vs 0.825) and is easier to explain.
- Class weighting is the main fix for the imbalanced target; the cost-sensitive threshold is the main lever for recall.
- Accuracy alone is misleading here: the final recall-first model has lower accuracy but finds far more churners.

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
