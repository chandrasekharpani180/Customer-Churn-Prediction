import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv(r"data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
X = df.drop(columns=["customerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([("num", StandardScaler(), num),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
scores = {}
for name, m in models.items():
    scores[name] = cross_val_score(Pipeline([("prep", prep), ("model", m)]),
                                   X_tr, y_tr, cv=5, scoring="roc_auc").mean()
    print(f"{name}: CV ROC-AUC {scores[name]:.3f}")

best = "Logistic Regression"  # ties on ROC-AUC, better recall on churners
pipe = Pipeline([("prep", prep), ("model", models[best])]).fit(X_tr, y_tr)
print("Best:", best)
print("Test ROC-AUC:", round(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1]), 3))
print(classification_report(y_te, pipe.predict(X_te)))
joblib.dump(pipe, "model.joblib")

# clean file for Power BI
out = df.copy()
out["ChurnFlag"] = y
out["TenureGroup"] = pd.cut(out["tenure"], [0, 12, 24, 36, 48, 60, 72],
                            labels=["01-12", "13-24", "25-36", "37-48", "49-60", "61-72"])
out.to_csv("powerbi/churn_clean.csv", index=False)
for c in ["Contract", "InternetService", "TechSupport", "PaymentMethod", "TenureGroup"]:
    print((out.groupby(c, observed=True)["ChurnFlag"].mean() * 100).round(1).to_dict())
