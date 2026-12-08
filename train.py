import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer, make_column_selector as selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks become NaN
X = df.drop(columns=["customerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), selector(dtype_include="number")),
    (OneHotEncoder(handle_unknown="ignore"), selector(dtype_exclude="number")),
)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42),
}
scores = {n: cross_val_score(make_pipeline(prep, m), X_train, y_train, cv=5, scoring="roc_auc").mean() for n, m in models.items()}
print("Cross-validation ROC-AUC:", {n: round(float(s), 3) for n, s in scores.items()})
best = max(scores, key=scores.get)
model = make_pipeline(prep, models[best]).fit(X_train, y_train)
print("Best model:", best)
print("Test ROC-AUC:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
print(classification_report(y_test, model.predict(X_test)))
