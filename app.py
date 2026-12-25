import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
model = st.cache_resource(joblib.load)("model.joblib")
data = pd.read_csv("churn.csv")
features = list(model.feature_names_in_)
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]


def predict_file(customers):
    X = customers[features].copy()
    X["SeniorCitizen"] = X["SeniorCitizen"].replace({"Yes": 1, "No": 0})
    for c in numeric + ["SeniorCitizen"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    ok = X.notna().all(axis=1)
    result = customers.copy()
    if ok.any():
        result.loc[ok, "ChurnRisk%"] = (model.predict_proba(X[ok])[:, 1] * 100).round(1)
    else:
        result["ChurnRisk%"] = float("nan")
    result["Prediction"] = "Not scored (missing values)"
    result.loc[ok, "Prediction"] = "Likely to stay"
    result.loc[result["ChurnRisk%"] >= 50, "Prediction"] = "Likely to churn"
    return result.sort_values("ChurnRisk%", ascending=False)


st.title("Customer Churn Predictor")
single, bulk = st.tabs(["One customer", "Upload a file"])

with single:
    yes_no = ["No", "Yes"]
    row = {}
    left, right = st.columns(2)
    row["tenure"] = left.slider("Tenure (months)", 1, 72, 12)
    row["MonthlyCharges"] = right.slider("Monthly charges (USD)", 18.0, 120.0, 70.0)
    row["TotalCharges"] = st.number_input("Total charges (USD)", 0.0, 10000.0,
                                          float(row["tenure"] * row["MonthlyCharges"]))
    row["SeniorCitizen"] = int(left.selectbox("Senior citizen", yes_no) == "Yes")
    others = [c for c in features if c not in numeric + ["SeniorCitizen"]]
    for i, c in enumerate(others):
        box = right if i % 2 == 0 else left
        row[c] = box.selectbox(c, sorted(data[c].unique()))
    if st.button("Predict", type="primary"):
        score = model.predict_proba(pd.DataFrame([row])[features])[0, 1]
        st.metric("Churn risk score", f"{score:.0%}")
        st.progress(float(score))
        if score >= 0.5:
            st.error("Likely to churn")
        else:
            st.success("Likely to stay")

with bulk:
    st.write("Upload a CSV or Excel file with one customer per row.")
    st.download_button("Download sample file", data.drop(columns="Churn").head(10).to_csv(index=False),
                       "sample_customers.csv", "text/csv")
    file = st.file_uploader("Customer file", type=["csv", "xlsx"])
    if file:
        is_csv = file.name.lower().endswith(".csv")
        customers = pd.read_csv(file) if is_csv else pd.read_excel(file)
        missing = [c for c in features if c not in customers.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            result = predict_file(customers)
            a, b = st.columns(2)
            a.metric("Customers", len(result))
            b.metric("Likely to churn", int((result["Prediction"] == "Likely to churn").sum()))
            st.dataframe(result, hide_index=True)
            st.download_button("Download results", result.to_csv(index=False),
                               "churn_predictions.csv", "text/csv")
