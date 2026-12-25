import joblib
import pandas as pd
from importlib import import_module

st = import_module("streamlit")

st.set_page_config(page_title="Customer Churn Predictor")
model = st.cache_resource(joblib.load)("model.joblib")
data = pd.read_csv("data/churn.csv")

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to estimate their churn risk.")

yes_no = ["No", "Yes"]
row = {}
left, right = st.columns(2)
row["tenure"] = left.slider("Tenure (months)", 1, 72, 12)
row["MonthlyCharges"] = right.slider("Monthly charges (USD)", 18.0, 120.0, 70.0)
row["TotalCharges"] = st.number_input("Total charges (USD)", 0.0, 10000.0,
                                      float(row["tenure"] * row["MonthlyCharges"]))
row["SeniorCitizen"] = int(left.selectbox("Senior citizen", yes_no) == "Yes")

cols = [c for c in data.columns if c not in
        ["customerID", "Churn", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]]
for i, c in enumerate(cols):
    box = right if i % 2 == 0 else left
    row[c] = box.selectbox(c, sorted(data[c].unique()))

if st.button("Predict", type="primary"):
    score = model.predict_proba(pd.DataFrame([row]))[0, 1]
    st.metric("Churn risk score", f"{score:.0%}")
    st.progress(float(score))
    if score >= 0.5:
        st.error("Likely to churn")
    else:
        st.success("Likely to stay")
