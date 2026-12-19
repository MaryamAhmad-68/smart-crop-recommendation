"""
Project 2: scikit-learn ML Pipeline - Smart Crop Recommendation
Predict the best crop from soil (N, P, K, pH) and weather (temperature, humidity, rainfall).

Data : Kaggle "Crop Recommendation Dataset" -> save as Crop_recommendation.csv in this folder
Run  : python3 train.py
"""
import json, os, sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import AddFeatures

# ---------- 1. Load data ----------
CSV = "Crop_recommendation.csv"
if not os.path.exists(CSV):
    sys.exit(f"Put {CSV} in this folder first (download it from Kaggle).")
df = pd.read_csv(CSV)
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X, y = df[FEATURES], df["label"]

# ---------- 2. Quick EDA findings (also shown in the dashboard) ----------
print("Rows:", len(df), "| Crops:", y.nunique(), "| Missing values:", int(df.isna().sum().sum()))
print("Wettest crop :", df.groupby("label").rainfall.mean().idxmax())
print("Hottest crop :", df.groupby("label").temperature.mean().idxmax())

# ---------- 3. Held-out test set (used only once, at the end) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Baseline: always guess the most common crop (any real model must beat this)
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
baseline_acc = accuracy_score(y_test, baseline.predict(X_test))
print("Class balance:", y.value_counts().min(), "-", y.value_counts().max(), "samples per crop (balanced)")
print("Baseline accuracy:", round(baseline_acc, 4))

# ---------- 4. ONE Pipeline: preprocessing + model ----------
ALL_COLS = FEATURES + ["npk_sum", "n_to_k"]   # original + engineered columns
pre = ColumnTransformer([("num", StandardScaler(), ALL_COLS)])  # scale every numeric column

pipe = Pipeline([
    ("features", AddFeatures()),          # step 1: custom transformer adds columns
    ("pre", pre),                         # step 2: ColumnTransformer scales them
    ("clf", LogisticRegression(max_iter=2000)),  # placeholder, swapped by the search
])

# ---------- 5. Cross-validated hyperparameter search ----------
param_grid = [
    {"clf": [LogisticRegression(max_iter=2000)], "clf__C": [1, 10, 100]},
    {"clf": [RandomForestClassifier(random_state=42)],
     "clf__n_estimators": [100, 300], "clf__max_depth": [None, 10]},
    {"clf": [KNeighborsClassifier()], "clf__n_neighbors": [3, 5, 7]},
]
search = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
print("Total fits:", 10 * 5, "(10 candidates x 5 folds) + 1 refit")
search.fit(X_train, y_train)  # scaling is re-fit inside every fold -> no data leakage
best = search.best_estimator_
print("Best model :", type(best.named_steps["clf"]).__name__, "| params:", search.best_params_)
print("Best CV accuracy:", round(search.best_score_, 4))

# ---------- 6. Score on the held-out test set ----------
pred = best.predict(X_test)
test_acc = accuracy_score(y_test, pred)
print("TEST accuracy:", round(test_acc, 4))
print(classification_report(y_test, pred))

# ---------- 7. Save everything the dashboard needs ----------
# (a) predictions as CSV
out = X_test.copy()
out["actual"], out["predicted"] = y_test.values, pred
out.to_csv("test_predictions.csv", index=False)

# (b) model comparison table from the CV search
cv = pd.DataFrame(search.cv_results_)
cv["model"] = cv["param_clf"].map(lambda c: type(c).__name__)
cv["params"] = cv["params"].map(lambda p: {k: v for k, v in p.items() if k != "clf"}).astype(str)
cv[["model", "params", "mean_test_score", "std_test_score", "rank_test_score"]].to_csv(
    "cv_results.csv", index=False)

# (c) feature importance (works for any model type)
imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=42)

# (d) metrics for the dashboard
labels = sorted(y.unique())
metrics = {
    "best_model": type(best.named_steps["clf"]).__name__,
    "best_params": {k: v for k, v in search.best_params_.items() if k != "clf"},
    "cv_accuracy": float(search.best_score_),
    "test_accuracy": float(test_acc),
    "baseline_accuracy": float(baseline_acc),
    "n_train": len(X_train), "n_test": len(X_test),
    "labels": labels,
    "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
    "report": classification_report(y_test, pred, output_dict=True),
    "importance": dict(zip(FEATURES, imp.importances_mean.tolist())),
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f)

# (e) the model itself
joblib.dump(best, "model.joblib")

# ---------- 8. Prove the saved model reloads ----------
reloaded = joblib.load("model.joblib")
assert (reloaded.predict(X_test) == pred).all()
print("Saved model reloads and gives identical predictions.")