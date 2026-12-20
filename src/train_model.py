"""Model building with experiment tracking.

Loads the train / test splits produced by prepare_data.py, tunes a
Random Forest and a Gradient Boosting classifier with GridSearchCV,
logs every tuned parameter combination to MLflow, evaluates the best
model on the test set and saves it to models/best_model.pkl so the
pipeline can commit it to the repository.
Run from the repository root:  python src/train_model.py
"""

import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ARTIFACT_DIR = "artifacts"
MODEL_DIR = "models"
TARGET = "ProdTaken"
EXPERIMENT_NAME = "Visit_with_Us_Wellness_Tourism"

# Models and the parameters to tune for each of them
MODELS = {
    "RandomForest": (
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10, None],
            "classifier__min_samples_split": [2, 5],
        },
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=42),
        {
            "classifier__n_estimators": [100, 150],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [2, 3],
        },
    ),
}


def build_preprocessor(X):
    """Impute + scale numeric columns, impute + one-hot encode text columns."""
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


def main():
    # Load the train / test data created by the data preparation job
    train_df = pd.read_csv(os.path.join(ARTIFACT_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(ARTIFACT_DIR, "test.csv"))
    X_train, y_train = train_df.drop(columns=TARGET), train_df[TARGET]
    X_test, y_test = test_df.drop(columns=TARGET), test_df[TARGET]
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    best = {"name": None, "cv_f1": -1.0, "estimator": None, "params": None}

    for model_name, (classifier, param_grid) in MODELS.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", classifier),
        ])
        grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)

        with mlflow.start_run(run_name=model_name):
            grid.fit(X_train, y_train)

            # Log every tuned parameter combination as a nested run
            results = grid.cv_results_
            for i, params in enumerate(results["params"]):
                with mlflow.start_run(run_name=f"{model_name}_candidate_{i}",
                                      nested=True):
                    mlflow.log_params(params)
                    mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
                    mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

            # Log the best combination for this model on the parent run
            mlflow.log_param("model", model_name)
            mlflow.log_params(grid.best_params_)
            mlflow.log_metric("best_cv_f1", grid.best_score_)

        print(f"{model_name}: best CV F1 = {grid.best_score_:.4f} "
              f"with {grid.best_params_}")

        if grid.best_score_ > best["cv_f1"]:
            best = {"name": model_name, "cv_f1": grid.best_score_,
                    "estimator": grid.best_estimator_,
                    "params": grid.best_params_}

    # Evaluate the selected model on the unseen test data
    model = best["estimator"]
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1_score": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
    }

    # Save the best model and its metrics so the pipeline can commit them
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    joblib.dump(model, model_path)
    with open(metrics_path, "w") as f:
        json.dump({"model": best["name"], "best_params": best["params"],
                   "cv_f1": best["cv_f1"], "test_metrics": metrics}, f, indent=2)

    with mlflow.start_run(run_name=f"best_model_{best['name']}"):
        mlflow.log_param("selected_model", best["name"])
        mlflow.log_params(best["params"])
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(metrics_path)

    print("\nMODEL TRAINING COMPLETED")
    print("-" * 40)
    print("Selected model  :", best["name"])
    print("Best parameters :", best["params"])
    for name, value in metrics.items():
        print(f"{name:<16}: {value:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, pred, zero_division=0))
    print("Model saved to", model_path)


if __name__ == "__main__":
    main()
