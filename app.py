# import streamlit as st
# import joblib
# import pandas as pd
# import numpy as np

# # Load models
# classifier = joblib.load("models/final_classifier.pkl")
# regressor = joblib.load("models/final_regressor.pkl")

# @st.cache_data
# def load_data():
#     df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\New folder\loan_data.csv")  # <- change name if needed
#     return df

# data_df = load_data()



# import shap
# import matplotlib.pyplot as plt

# # after classifier = joblib.load(...)
# # WARNING: this assumes classifier is a Pipeline(preproc, model)
# try:
#     preproc = classifier.named_steps['preproc']
#     model = classifier.named_steps['model']
#     explainer = shap.TreeExplainer(model)
# except Exception:
#     preproc = None
#     explainer = None

# # Features used in model
# FEATURES = ['Gender','Married','Dependents','Education','Self_Employed',
#             'ApplicantIncome','CoapplicantIncome','LoanAmount',
#             'Loan_Amount_Term','Credit_History','Property_Area']

# # Default values for missing inputs
# DEFAULTS = {
#     'Gender': 'Male',
#     'Married': 'No',
#     'Dependents': '0',
#     'Education': 'Graduate',
#     'Self_Employed': 'No',
#     'ApplicantIncome': 2500,
#     'CoapplicantIncome': 0.0,
#     'LoanAmount': 120.0,
#     'Loan_Amount_Term': 360.0,
#     'Credit_History': 1.0,
#     'Property_Area': 'Urban'
# }

# # Prepare DataFrame for prediction
# def prepare_input(input_dict):
#     data = {k: input_dict.get(k, DEFAULTS[k]) for k in FEATURES}
#     df_input = pd.DataFrame([data])
    
#     numeric_cols = ['ApplicantIncome','CoapplicantIncome','LoanAmount',
#                     'Loan_Amount_Term','Credit_History']
    
#     for col in numeric_cols:
#         df_input[col] = pd.to_numeric(df_input[col], errors='coerce')
    
#     return df_input

# # Predict loan approval
# def predict_loan_status(input_dict):
#     df_input = prepare_input(input_dict)
#     prob = classifier.predict_proba(df_input)[0][1]
#     pred_label = int(prob >= 0.5)
#     pred_text = "Approved" if pred_label == 1 else "Rejected"
#     return pred_text, prob

# # Predict financial score
# def predict_financial_score(input_dict):
#     df_input = prepare_input(input_dict)
#     score = regressor.predict(df_input)[0]
#     return score

# def get_risk_category(score, prob, credit_history):
#     """
#     Simple risk rule combining financial score, approval probability and credit history.
#     Tune thresholds as you like.
#     """
#     # Normalise missing values
#     score = float(score)
#     prob = float(prob)
#     ch = float(credit_history)

#     if ch == 0:
#         return "HIGH RISK"

#     if score >= 80 and prob >= 0.7:
#         return "LOW RISK"
#     elif score >= 50 and prob >= 0.4:
#         return "MEDIUM RISK"
#     else:
#         return "HIGH RISK"

# def shap_for_single_input(df_input):
#     if explainer is None or preproc is None:
#         return None

#     # transform input
#     X_trans = preproc.transform(df_input)

#     # get shap values (handle old/new versions)
#     try:
#         shap_values = explainer.shap_values(X_trans)
#         vals = shap_values[0]
#     except Exception:
#         vals = explainer(X_trans).values[0]

#     # get feature names from preprocessor
#     try:
#         ohe = preproc.named_transformers_['cat'].named_steps['ohe']
#         cat_names = ohe.get_feature_names_out(
#             ['Gender','Married','Dependents','Education','Self_Employed','Property_Area']
#         )
#         feature_names = [
#             'ApplicantIncome','CoapplicantIncome','LoanAmount',
#             'Loan_Amount_Term','Credit_History'
#         ] + list(cat_names)
#     except Exception:
#         # fallback
#         feature_names = [f"f{i}" for i in range(len(vals))]

#     # build bar chart (top 8 by |SHAP|)
#     shap_df = pd.DataFrame({
#         "feature": feature_names,
#         "value": vals
#     }).set_index("feature")
#     shap_df["abs"] = shap_df["value"].abs()
#     top = shap_df.sort_values("abs", ascending=False).head(8)

#     fig, ax = plt.subplots()
#     top["value"].plot(kind="barh", ax=ax)
#     ax.set_title("SHAP feature impact for this applicant")
#     ax.set_xlabel("SHAP value (positive = pushes towards approval)")
#     plt.tight_layout()
#     return fig

# # Streamlit UI
# tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Analytics & Dashboard"])

# # ---------------- TAB 1 ----------------
# with tab1:
#     st.title("💰 AI Powered Financial Decision and Risk Prediction Engine")
#     st.write("Enter applicant details below to predict **Loan Approval** and **Financial Score**.")

#     # Sidebar inputs
#     with st.sidebar:
#         st.header("Applicant Information")
    
#         Gender = st.selectbox("Gender", ["Male", "Female"])
#         Married = st.selectbox("Married", ["Yes", "No"])
#         Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
#         Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
#         Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
    
#         ApplicantIncome = st.number_input("Applicant Income", min_value=0, value=2500)
#         CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0, value=0)
#         LoanAmount = st.number_input("Loan Amount (in thousands)", min_value=0, value=120)
#         Loan_Amount_Term = st.number_input("Loan Term (in days)", min_value=0, value=360)
    
#         Credit_History = st.selectbox("Credit History", [1.0, 0.0])
#         Property_Area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    
#         submit = st.button("Predict")

#     # On Click: Prediction
#     if submit:
#         data = {
#             'Gender': Gender,
#             'Married': Married,
#             'Dependents': Dependents,
#             'Education': Education,
#             'Self_Employed': Self_Employed,
#             'ApplicantIncome': ApplicantIncome,
#             'CoapplicantIncome': CoapplicantIncome,
#             'LoanAmount': LoanAmount,
#             'Loan_Amount_Term': Loan_Amount_Term,
#             'Credit_History': Credit_History,
#             'Property_Area': Property_Area
#         }

#         loan_status, prob = predict_loan_status(data)
#         score = predict_financial_score(data)
#         risk_cat = get_risk_category(score, prob, Credit_History)

#         st.subheader("📊 Prediction Results")
#         st.write("### Loan Decision:", f"**{loan_status}**")
#         st.write(f"**Approval Probability:** {prob:.4f}")
#         st.write(f"**Financial Score:** {score:.2f}")
#         st.write(f"**Risk Category:** 🛡️ **{risk_cat}**")

#         # SHAP Explanation
#         with st.expander("🔍 Why did the model make this decision? (SHAP explanation)"):
#             shap_fig = shap_for_single_input(prepare_input(data))
#             if shap_fig is None:
#                 st.write("SHAP explanation not available.")
#             else:
#                 st.pyplot(shap_fig)

# # ---------------- TAB 2 ----------------
# with tab2:
#     st.markdown("### Overall Loan & Risk Analytics")

#     col1, col2 = st.columns(2)
#     with col1:
#         st.write("Approval Rate")
#         st.bar_chart(data_df['Loan_Status'].value_counts())

#     with col2:
#         st.write("Property Area Distribution")
#         st.bar_chart(data_df['Property_Area'].value_counts())

#     st.write("Income vs Loan Amount")
#     st.scatter_chart(data_df[['ApplicantIncome','LoanAmount']])

# st.write("---")
# st.caption("I have built a hybrid ML engine using both Classification & Regression models for financial risk prediction.")

import streamlit as st
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go   # NEW FOR RISK GAUGE

# Page setup
st.set_page_config(page_title="AI Financial Decision Engine", page_icon="💰", layout="wide")

# Load models
classifier = joblib.load("models/final_classifier.pkl")
regressor = joblib.load("models/final_regressor.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\New folder\loan_data.csv")
    return df

data_df = load_data()

# SHAP setup
try:
    preproc = classifier.named_steps['preproc']
    model = classifier.named_steps['model']
    explainer = shap.TreeExplainer(model)
except Exception:
    preproc = None
    explainer = None

# Feature definitions
FEATURES = [
    'Gender','Married','Dependents','Education','Self_Employed',
    'ApplicantIncome','CoapplicantIncome','LoanAmount',
    'Loan_Amount_Term','Credit_History','Property_Area'
]

DEFAULTS = {
    'Gender': 'Male',
    'Married': 'No',
    'Dependents': '0',
    'Education': 'Graduate',
    'Self_Employed': 'No',
    'ApplicantIncome': 2500,
    'CoapplicantIncome': 0.0,
    'LoanAmount': 120.0,
    'Loan_Amount_Term': 360.0,
    'Credit_History': 1.0,
    'Property_Area': 'Urban'
}

def prepare_input(input_dict):
    data = {k: input_dict.get(k, DEFAULTS[k]) for k in FEATURES}
    df_input = pd.DataFrame([data])
    numeric = ['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History']
    for c in numeric:
        df_input[c] = pd.to_numeric(df_input[c], errors="coerce")
    return df_input

def predict_loan_status(input_dict):
    df_input = prepare_input(input_dict)
    prob = classifier.predict_proba(df_input)[0][1]
    pred = "Approved" if prob >= 0.5 else "Rejected"
    return pred, prob

def predict_financial_score(input_dict):
    df_input = prepare_input(input_dict)
    return regressor.predict(df_input)[0]

def get_risk_category(score, prob, credit_history):
    score = float(score); prob = float(prob); ch = float(credit_history)
    if ch == 0: return "HIGH RISK"
    if score >= 80 and prob >= 0.7: return "LOW RISK"
    elif score >= 50 and prob >= 0.4: return "MEDIUM RISK"
    else: return "HIGH RISK"

# ---------- NEW: RISK GAUGE ----------
def risk_to_numeric(risk):
    if risk == "LOW RISK": return 25
    if risk == "MEDIUM RISK": return 60
    return 85

def risk_gauge(risk_cat):
    value = risk_to_numeric(risk_cat)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": f"Risk Level: {risk_cat}"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "black"},
            "steps": [
                {"range": [0, 40], "color": "green"},
                {"range": [40, 70], "color": "yellow"},
                {"range": [70, 100], "color": "red"},
            ],
        }
    ))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    return fig

# ---------- SHAP EXPLANATION ----------
def shap_for_single_input(df_input):
    if explainer is None or preproc is None:
        return None

    X_trans = preproc.transform(df_input)
    try:
        shap_vals = explainer.shap_values(X_trans)[0]
    except:
        shap_vals = explainer(X_trans).values[0]

    try:
        ohe = preproc.named_transformers_['cat'].named_steps['ohe']
        cat_names = ohe.get_feature_names_out(
            ['Gender','Married','Dependents','Education','Self_Employed','Property_Area']
        )
        feature_names = [
            'ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History'
        ] + list(cat_names)
    except:
        feature_names = [f"f{i}" for i in range(len(shap_vals))]

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "value": shap_vals
    }).set_index("feature")

    shap_df["abs"] = shap_df["value"].abs()
    top = shap_df.sort_values("abs", ascending=False).head(8)

    fig, ax = plt.subplots()
    top["value"].plot(kind="barh", ax=ax)
    ax.set_title("SHAP feature impact for this applicant")
    ax.set_xlabel("SHAP (positive → pushes toward approval)")
    plt.tight_layout()
    return fig


# ============= UI START =============

tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Analytics & Dashboard"])

with tab1:

    # ---------------- NEW UI HEADER ----------------
    st.markdown(
        """
        <h1 style='text-align:center; color:#1F4E79;'>💰 AI Financial Decision & Risk Prediction Engine</h1>
        <p style='text-align:center; color:gray;'>Predict Loan Approval, Financial Score & Applicant Risk Level</p>
        """,
        unsafe_allow_html=True
    )

    # ================= SIDEBAR FORM =================
    with st.sidebar:
        st.header("Applicant Information")

        Gender = st.selectbox("Gender", ["Male", "Female"])
        Married = st.selectbox("Married", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
        ApplicantIncome = st.number_input("Applicant Income", min_value=0, value=2500)
        CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0, value=0)
        LoanAmount = st.number_input("Loan Amount (in thousands)", min_value=0, value=120)
        Loan_Amount_Term = st.number_input("Loan Term (in days)", min_value=0, value=360)
        Credit_History = st.selectbox("Credit History", [1.0, 0.0])
        Property_Area = st.selectbox("Property Area", ["Urban","Semiurban","Rural"])

        submit = st.button("Predict")

    # ================= PREDICTION OUTPUT =================
    if submit:
        data = {
            'Gender': Gender, 'Married': Married, 'Dependents': Dependents,
            'Education': Education, 'Self_Employed': Self_Employed,
            'ApplicantIncome': ApplicantIncome, 'CoapplicantIncome': CoapplicantIncome,
            'LoanAmount': LoanAmount, 'Loan_Amount_Term': Loan_Amount_Term,
            'Credit_History': Credit_History, 'Property_Area': Property_Area
        }

        loan_status, prob = predict_loan_status(data)
        score = predict_financial_score(data)
        risk_cat = get_risk_category(score, prob, Credit_History)

        st.subheader("📊 Prediction Summary")

        c1, c2, c3 = st.columns(3)
        c1.metric("Loan Decision", loan_status)
        c2.metric("Approval Probability", f"{prob:.2f}")
        c3.metric("Financial Score", f"{score:.2f}")

        st.markdown(f"### 🛡️ Risk Category: **{risk_cat}**")

        # Display risk gauge
        st.plotly_chart(risk_gauge(risk_cat), use_container_width=True)

        # SHAP explanation
        with st.expander("🔍 Why did the model make this decision? (SHAP Explanation)"):
            shap_fig = shap_for_single_input(prepare_input(data))
            if shap_fig is None:
                st.write("SHAP explanation not available.")
            else:
                st.pyplot(shap_fig)


# ----------- TAB 2 (Analytics) -----------
with tab2:
    st.markdown("## 📊 Loan & Risk Analytics Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Loan Approval Distribution")
        st.bar_chart(data_df['Loan_Status'].value_counts())

    with col2:
        st.write("Property Area Distribution")
        st.bar_chart(data_df['Property_Area'].value_counts())

    st.write("Income vs Loan Amount")
    st.scatter_chart(data_df[['ApplicantIncome','LoanAmount']])

st.write("---")
st.caption("Hybrid ML engine using Classification + Regression for financial decisioning.")
