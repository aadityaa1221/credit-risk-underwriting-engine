# 🏦 Credit Risk Underwriting Engine

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-green.svg)](https://shap.readthedocs.io/)

## 📌 Overview
Digital lenders and NBFCs face a dual optimization problem: approving applicants who will default leads to direct financial loss, while rejecting applicants who would have repaid leads to lost interest revenue and financial exclusion. 

This project is an end-to-end Machine Learning underwriting engine built to predict the probability of loan default. It prioritizes business-cost-weighted metrics over raw accuracy and includes regulatory-compliant explainability for every automated decision.

## ✨ Key Technical Highlights
* **Advanced Imbalance Handling:** The historical file named DATA exhibited a severe class imbalance (~6.7% default rate). This was addressed using **SMOTE** to synthesize minority class samples for training, while evaluation strictly relied on Precision-Recall AUC (PR-AUC) to reflect real-world performance.
* **Reject Inference (Selection Bias Correction):** Built a hard-cutoff pseudo-labeling pipeline to infer repayment outcomes for 5,000 historically rejected, unlabelled applicants. Feeding this back into the model successfully corrected the selection bias inherent in historical approval data.
* **Regulatory Explainability (SHAP):** Implemented `TreeExplainer` to break open the XGBoost black box. The dashboard generates real-time Waterfall plots to provide exact reason codes for rejections, satisfying the requirement for Adverse Action Notices.
* **Domain-Specific Feature Engineering:** Engineered bespoke financial ratios, including Debt-to-Income (DTI), Total Delinquencies, and Disposable Income per Dependent, derived directly from the file named DATA.

## 🚀 The Dashboard 
The project includes a real-time Streamlit web application acting as an underwriter's copilot. It takes in live applicant data, scales the features, runs the augmented XGBoost model, and instantly generates a business decision alongside a SHAP waterfall plot to explain the risk factors.

## 📁 Repository Structure
```text
├── app.py                   # Streamlit dashboard application code
├── notebook.ipynb           # Complete EDA, SMOTE, ML training, and Reject Inference pipeline
├── requirements.txt         # Dependencies for deployment
├── credit_risk_model.pkl    # Exported XGBoost model (Augmented with Reject Inference)
├── scaler.pkl               # Exported StandardScaler
├── feature_columns.pkl      # Column mapping for production inputs
└── README.md                # Project documentation
