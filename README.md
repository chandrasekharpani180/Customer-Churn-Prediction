# Customer Churn Analysis and Prediction
EDA, Power BI dashboard, Machine Learning model and Streamlit app on the IBM Telco
Customer Churn sample dataset (7,043 customers).

## Findings
- Overall churn is about 27%.
- Month-to-month contracts churn at 42.7%, two-year contracts at 2.8%.
- First-year customers churn at 47.7%.
- Fiber optic customers churn at 41.9%, electronic check payers at 45.3%.

## Model
Logistic regression (class-balanced), compared with random forest and gradient boosting
by 5-fold cross-validated ROC-AUC. Run `python_train.py` for the metrics.

## Run
    pip install -r requirements.txt
    Training_Data.py
    StreamLit_App.py
