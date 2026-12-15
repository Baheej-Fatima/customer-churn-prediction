"""Train the lightweight churn model used by the app (only 7 inputs)."""
import json
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CAT = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]
NUM = ["tenure", "MonthlyCharges"]

d = pd.read_csv("cleaned_dataset.csv")
X = pd.get_dummies(d[CAT], drop_first=True, dtype=int).join(d[NUM])
y = d["Churn"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = Pipeline([("scaler", StandardScaler()),
                  ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42))]).fit(Xtr, ytr)
p = model.predict_proba(Xte)[:, 1]
pred = p >= 0.5
metrics = dict(Accuracy=accuracy_score(yte, pred), Precision=precision_score(yte, pred),
               Recall=recall_score(yte, pred), F1=f1_score(yte, pred), AUC=roc_auc_score(yte, p))
print({k: round(v, 3) for k, v in metrics.items()})

joblib.dump(model, "models/churn_model_lite.pkl")
json.dump({"features": list(X.columns), "metrics": metrics}, open("models/churn_model_lite_info.json", "w"), indent=2)
