import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

EXPERIMENT_NAME = "Car-Evaluation-Experiment"
mlflow.set_experiment(EXPERIMENT_NAME)

URL = "https://uci.edu"
COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv(URL, names=COLUMNS)

X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

categories = [
    ["low", "med", "high", "vhigh"],  # buying
    ["low", "med", "high", "vhigh"],  # maint
    ["2", "3", "4", "5more"],         # doors
    ["2", "4", "more"],               # persons
    ["small", "med", "big"],          # lug_boot
    ["low", "med", "high"],           # safety
]
encoder = OrdinalEncoder(categories=categories)
X_train_encoded = encoder.fit_transform(X_train)
X_test_encoded = encoder.transform(X_test)

params = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
}

with mlflow.start_run(run_name="RandomForest_Baseline") as run:
    # Train model
    model = RandomForestClassifier(**params)
    model.fit(X_train_encoded, y_train)

    y_pred = model.predict(X_test_encoded)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    artifact_path = "../backend/model.joblib"
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    joblib.dump({"model": model, "encoder": encoder}, artifact_path)
    mlflow.log_artifact(artifact_path, artifact_path="model_bundle")

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="sklearn_model",
        registered_model_name="CarEvaluationClassifier",
    )

    print(f"Run ID: {run.info.run_id}")
    print(f"Accuracy: {acc:.4f} | F1-score: {f1:.4f}")
    print("Model successfully registered as 'CarEvaluationClassifier'.")