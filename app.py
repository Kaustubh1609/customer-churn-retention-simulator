import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Customer Churn & Retention Simulator",
    page_icon="📉",
    layout="wide",
)

# Must match Day 3 feature engineering exactly
def add_features(df_in: pd.DataFrame) -> pd.DataFrame:
    data = df_in.copy()
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    data["num_services"] = (data[service_cols] == "Yes").sum(axis=1)
    data["avg_monthly_spend"] = data["TotalCharges"] / (data["tenure"] + 1)
    data["charge_diff"] = data["MonthlyCharges"] - data["avg_monthly_spend"]
    data["is_new_customer"] = (data["tenure"] <= 6).astype(int)
    data["fiber_no_support"] = (
        (data["InternetService"] == "Fiber optic") & (data["TechSupport"] == "No")
    ).astype(int)
    return data

@st.cache_resource
def load_bundle():
    return joblib.load("churn_model_bundle.joblib")

bundle = load_bundle()
pipe = bundle["pipeline"]
preprocessor = pipe.named_steps["preprocess"]
lgbm_model = pipe.named_steps["classifier"]

@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(lgbm_model)

explainer = load_explainer()

# Sidebar: interactive business assumptions
st.sidebar.header("💰 Retention Economics")
ltv_value = st.sidebar.number_input(
    "Customer Value Saved (₹)", min_value=500, max_value=50000,
    value=int(bundle["ltv_value"]), step=500
)
offer_cost = st.sidebar.number_input(
    "Retention Offer Cost (₹)", min_value=50, max_value=10000,
    value=int(bundle["offer_cost"]), step=50
)
save_rate = st.sidebar.slider(
    "Expected Offer Save Rate", min_value=0.05, max_value=0.90,
    value=float(bundle["save_rate"]), step=0.05
)

break_even_threshold = offer_cost / (save_rate * ltv_value)
st.sidebar.divider()
st.sidebar.metric("Break-even Churn Threshold", f"{break_even_threshold:.1%}")
st.sidebar.caption(
    f"Model: **{bundle['model_name']}**  \n"
    f"Saved optimal threshold: **{bundle['best_threshold']:.0%}**"
)

# Header
st.title("📉 Customer Churn Prediction & Retention Simulator")
st.write(
    "Estimate a customer's churn risk, inspect the top drivers via **SHAP**, "
    "and check whether offering a retention discount generates positive expected ROI."
)

tab_sim, tab_insights = st.tabs(["Interactive Simulator", "Model & Global Drivers"])

with tab_sim:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Account & Billing")
        tenure = st.slider("Tenure (months)", 0, 72, 4)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        monthly_charges = st.number_input("Monthly Charges (₹ or $)", 18.0, 120.0, 85.0, step=1.0)
        total_charges = st.number_input(
            "Total Charges", 0.0, 10000.0, float(round(tenure * monthly_charges, 2)), step=10.0
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    with col2:
        st.subheader("Customer Profile")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    with col3:
        st.subheader("Internet & Add-ons")
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    customer_raw = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    customer_fe = add_features(customer_raw)
    prob = float(pipe.predict_proba(customer_fe)[0, 1])

    # Expected ROI math
    expected_saved = prob * save_rate * ltv_value
    expected_net_roi = expected_saved - offer_cost
    should_target = expected_net_roi > 0

    if prob >= 0.50:
        risk_tier = "🔴 High Risk"
    elif prob >= break_even_threshold:
        risk_tier = "🟠 Medium Risk"
    else:
        risk_tier = "🟢 Low Risk"

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Churn Probability", f"{prob:.1%}")
    m2.metric("Risk Tier", risk_tier)
    m3.metric("Expected Net ROI of Offer", f"₹{expected_net_roi:,.0f}")
    m4.metric("Recommendation", "Send Offer ✅" if should_target else "Do Not Spend ⏸️")

    if should_target:
        st.success(
            f"**Action:** Target this customer with a retention offer. "
            f"At {prob:.1%} churn risk, expected saved value (₹{expected_saved:,.0f}) exceeds offer cost (₹{offer_cost:,.0f})."
        )
    else:
        st.info(
            f"**Action:** Hold retention budget. At {prob:.1%} churn risk, expected saved value "
            f"(₹{expected_saved:,.0f}) is below the ₹{offer_cost:,.0f} offer cost."
        )

    # Local SHAP explanation for this customer
    X_trans = preprocessor.transform(customer_fe)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    raw_names = preprocessor.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    shap_exp = explainer(pd.DataFrame(X_trans, columns=clean_names))
    if len(shap_exp.shape) == 3:
        shap_exp = shap_exp[:, :, 1]

    contrib_df = pd.DataFrame({
        "Feature": clean_names,
        "SHAP Impact": shap_exp.values[0],
    })
    contrib_df["Abs Impact"] = contrib_df["SHAP Impact"].abs()
    top_drivers = contrib_df.sort_values("Abs Impact", ascending=False).head(6)

    st.subheader("Why this prediction? (Top 6 SHAP Drivers)")
    left, right = st.columns(2)
    with left:
        st.markdown("**Factors pushing risk UP**")
        up = top_drivers[top_drivers["SHAP Impact"] > 0]
        if up.empty:
            st.write("No major risk-increasing factors.")
        for _, row in up.iterrows():
            st.write(f"- `{row['Feature']}` (+{row['SHAP Impact']:.2f})")
    with right:
        st.markdown("**Factors keeping customer LOYAL**")
        down = top_drivers[top_drivers["SHAP Impact"] < 0]
        if down.empty:
            st.write("No major retention-boosting factors.")
        for _, row in down.iterrows():
            st.write(f"- `{row['Feature']}` ({row['SHAP Impact']:.2f})")

with tab_insights:
    st.subheader("Global Churn Drivers (SHAP Summary)")
    st.image("shap_summary.png", use_container_width=True)
    st.markdown(
        """
        ### Key Findings from the Project
        - Feature engineering (especially `charge_diff`: current bill vs. historical average) improved PR-AUC from **0.63** to **0.66**.
        - Tuning the decision threshold from **0.50 → 0.22** using business economics increased churner recall from **52.4% to 85.0%** and lifted expected net profit from **₹2,64,100 to ₹3,51,300** on the test set (1,409 customers).
        """
    )
