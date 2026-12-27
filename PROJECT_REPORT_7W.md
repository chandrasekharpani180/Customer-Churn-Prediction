# Customer Churn Project: The 7 Ws
**Chandrasekhar Pani** | [Live app](https://customer-churn-prediction-fpct8ahl3tzkrybt5gy76y.streamlit.app/) | [GitHub](https://github.com/chandrasekharpani180/Customer-Churn-Prediction)

## 1. Why did I build it?
To practise the full data analyst workflow on one business problem: from raw data to findings,
a dashboard, a model and an app that a non-technical person can use.

## 2. What was the business problem?
A telecom company is losing customers. In this dataset 1,869 of 7,043 left, about 27%.
The churned customers account for 139.13K in monthly charges. The company needs to know who is
likely to leave and where to focus retention.

## 3. Who is it for?
- **Retention team:** which customers to contact first.
- **Marketing team:** which segments to target with offers.
- **Managers:** how large the problem is and where it is concentrated.

## 4. What did I analyze?
Demographics, services, contract type, tenure, billing, payment method and charges, using
Python for exploratory analysis, Power BI for the dashboard and scikit-learn for the model.

## 5. What insights did I find?
- Month-to-month customers churn at 42.7%, against 2.8% on two-year contracts.
- 47.7% of customers in their first 12 months left.
- Fiber optic customers churn at 41.9%.
- Electronic check payers churn at 45.3%.
- Among internet users, churn is 41.6% without tech support and 15.2% with it.

## 6. What do I recommend?
- Test an incentive to move new month-to-month customers to longer contracts.
- Set up check-ins during the first year.
- Trial bundled tech support for a group and compare its churn with a similar group.
- Investigate fiber optic complaints, pricing and service quality.
- Find out why electronic check payers leave, and test an automatic payment offer.

## 7. What decision does it help someone make?
**Whom to contact, and with what offer.** The app scores a customer list and sorts it by risk,
so a team with a limited budget can start at the top.

## How far to trust it
The model (logistic regression) has a test ROC-AUC of 0.835 and catches 80% of churners, but only
49% of flagged customers actually churned. The data is a single sample snapshot with no
prediction cutoff, and the findings are associations, not proof of cause.
