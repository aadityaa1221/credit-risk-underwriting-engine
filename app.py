import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import xgboost as xgb

st.set_page_config(page_title="Credit Risk Underwriting Dashboard", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load('credit_risk_model.pkl')
    scaler = joblib.load('scaler.pkl')
    cols = joblib.load('feature_columns.pkl')
    return model, scaler, cols

xgb_model, scaler, feature_columns = load_assets()

st.title("🏦 Credit Risk Underwriting Dashboard")
st.markdown("Enter applicant details below to evaluate their probability of default based on the patterns learned from the historical **DATA** file.")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics & Income")
    age = st.slider("Age", 18, 80, 35)
    income = st.number_input("Monthly Income ($)", min_value=0, value=5000)
    dependents = st.slider("Number of Dependents", 0, 10, 1)

with col2:
    st.subheader("Debt & Credit")
    utilization = st.slider("Credit Utilization (0-2)", 0.0, 2.0, 0.3, step=0.01)
    dti = st.slider("Debt-to-Income Ratio", 0.0, 2.0, 0.4, step=0.01)
    open_lines = st.slider("Open Credit Lines", 0, 30, 5)
    real_estate = st.slider("Real Estate Loans", 0, 10, 1)

with col3:
    st.subheader("Delinquency History")
    late_30_59 = st.slider("Times 30-59 Days Late", 0, 15, 0)
    late_60_89 = st.slider("Times 60-89 Days Late", 0, 15, 0)
    late_90plus = st.slider("Times 90+ Days Late", 0, 15, 0)

if st.button("Evaluate Applicant", type="primary"):
    with st.spinner("Analyzing risk profile..."):
        
        total_delinquencies = late_30_59 + late_60_89 + late_90plus
        income_per_dep = income / (dependents + 1)
        monthly_debt = dti * income
        
        input_dict = {
            'RevolvingUtilizationOfUnsecuredLines': utilization,
            'age': age,
            'NumberOfTime30-59DaysPastDueNotWorse': late_30_59,
            'DebtRatio': dti,
            'MonthlyIncome': income,
            'NumberOfOpenCreditLinesAndLoans': open_lines,
            'NumberOfTimes90DaysLate': late_90plus,
            'NumberRealEstateLoansOrLines': real_estate,
            'NumberOfTime60-89DaysPastDueNotWorse': late_60_89,
            'NumberOfDependents': dependents,
            'TotalDelinquencies': total_delinquencies,
            'IncomePerDependent': income_per_dep,
            'MonthlyDebt': monthly_debt
        }
        
        
        input_df = pd.DataFrame([input_dict])[feature_columns]
       
        input_scaled = pd.DataFrame(scaler.transform(input_df), columns=feature_columns)
        
        risk_prob = xgb_model.predict_proba(input_scaled)[0, 1]
        
        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.subheader("Underwriting Decision")
            if risk_prob > 0.20:
                st.error(f"🔴 REJECTED")
                st.markdown(f"**Probability of Default:** {risk_prob:.2%}")
                st.caption("Risk exceeds the 20% tolerance threshold.")
            else:
                st.success(f"🟢 APPROVED")
                st.markdown(f"**Probability of Default:** {risk_prob:.2%}")
                st.caption("Risk is within acceptable parameters.")
                
        with res_col2:
            st.subheader("Decision Explanation (Regulatory SHAP)")
            st.caption("This waterfall chart explains exactly which factors increased (red) or decreased (blue) this specific applicant's risk score.")
            
            explainer = shap.TreeExplainer(xgb_model)
            shap_values_single = explainer(input_scaled)
            
            fig, ax = plt.subplots(figsize=(8, 4))
            shap.plots.waterfall(shap_values_single[0], show=False)
            st.pyplot(fig)
            plt.clf()