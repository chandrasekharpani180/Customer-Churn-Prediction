# Customer Churn Analysis and Prediction
EDA, Power BI dashboard, machine learning model and Streamlit app on the IBM Telco
Customer Churn sample dataset (7,043 customers).

[Full project documentation](PROJECT_DOCUMENTATION.md)

**Live app:** https://customer-churn-prediction-fpct8ahl3tzkrybt5gy76y.streamlit.app/

## Dashboard
![Overview](dashboard_SS1.jpg)
![Drivers](dashboard_SS2.jpg)

## Findings
- Overall churn is about 27%.
- Month-to-month contracts churn at 42.7%, two-year contracts at 2.8%.
- First-year customers churn at 47.7%.
- Fiber optic customers churn at 41.9%, electronic check payers at 45.3%.

## Model
Logistic regression (class-balanced), compared with random forest and gradient boosting
by 5-fold cross-validated ROC-AUC. The app scores one customer or a CSV/Excel file.

## Run
    pip install -r requirements.txt
    python python_train.py
    streamlit run app.py
