# Customer Churn Analysis and Prediction
**Author:** Chandrasekhar Pani

[Live app](https://customer-churn-prediction-fpct8ahl3tzkrybt5gy76y.streamlit.app/) | [GitHub](https://github.com/chandrasekharpani180/Customer-Churn-Prediction)

## 1. Objective
Find out which telecom customers leave, what is associated with leaving, and flag customers at risk.

## 2. Data
IBM Telco Customer Churn sample dataset: 7,043 customers, 21 columns covering demographics,
services, contract, billing and the target, `Churn`. 1,869 customers churned.

## 3. Data preparation
- Converted `TotalCharges` to numeric and removed 11 rows where it was blank (7,032 remain).
- Dropped `customerID` from the model features.
- Created `ChurnFlag` and `TenureGroup` for the dashboard.
- Scaled numeric columns and one-hot encoded categorical columns.

## 4. Key findings
| Segment | Churn rate |
|---|---|
| Overall | 26.6% |
| Month-to-month contract | 42.7% |
| Two-year contract | 2.8% |
| Tenure 1 to 12 months | 47.7% |
| Fiber optic internet | 41.9% |
| Electronic check payment | 45.3% |
| Without tech support (internet users) | 41.6% |
| With tech support | 15.2% |

## 5. Power BI dashboard
KPI cards, churn rate by customer segment, a drivers page and slicers.

## 6. Model
Three models were compared with 5-fold cross-validation on the training data (80/20 split).

| Model | CV ROC-AUC |
|---|---|
| Logistic regression | 0.846 |
| Random forest | 0.845 |
| Gradient boosting | 0.846 |

Class-balanced logistic regression was chosen: ROC-AUC was effectively tied and it is simple
to explain. On the test set: ROC-AUC 0.835, recall 0.80, precision 0.49, accuracy 0.73.

## 7. Streamlit app
Scores one customer from a form, or a whole CSV/Excel file with downloadable results.
A score of 50% or more is marked "Likely to churn".

## 8. Suggested actions
- Test offers that move new month-to-month customers to longer contracts.
- Add support during the first year.
- Test whether bundling tech support reduces churn.

## 9. Limitations
- Sample data, so results may not apply to a real business.
- Findings show association, not cause.
- About half of the customers flagged do not actually churn.
- The risk score is not a calibrated probability.

## 10. How to run
    pip install -r requirements.txt
    python python_train.py
    streamlit run app.py
