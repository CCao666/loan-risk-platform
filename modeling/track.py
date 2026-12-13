"""Import a completed local model comparison into the MLflow file store."""

import csv
import json
import os
from hashlib import sha256
from pathlib import Path

import mlflow

from modeling.paths import REPORTS


def main():
    comparison = REPORTS / "model_comparison.csv"
    metadata = REPORTS / "experiment.json"
    details = json.loads(metadata.read_text())
    airflow_run = os.environ.get("LOAN_AIRFLOW_RUN_ID", "")
    batch = sha256(comparison.read_bytes() + metadata.read_bytes() + airflow_run.encode()).hexdigest()

    store = Path(os.environ.get("LOAN_MLFLOW_DIR", REPORTS / "mlruns"))
    mlflow.set_tracking_uri(store.resolve().as_uri())
    experiment = mlflow.set_experiment("loan-risk-platform")
    existing = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.comparison_batch = '{batch}'",
        output_format="list",
    )
    completed = {run.info.run_name for run in existing if run.info.status == "FINISHED"}
    training = {key: details[key] for key in ("seed", "train_rows", "test_rows")}

    with comparison.open(newline="") as source:
        for row in csv.DictReader(source):
            name = row.pop("model")
            if name in completed:
                continue

            strategy = row.pop("imbalance_strategy")
            params = {**training, "imbalance_strategy": strategy}
            if strategy == "scale_pos_weight":
                params["scale_pos_weight"] = details["positive_weight"]
            if strategy == "smote":
                params["smote_rows"] = details["smote_rows"]

            tags = {
                "comparison_batch": batch,
                "source": "Airflow" if airflow_run else "imported from model_comparison.csv",
                "best_model": str(name == details["best_model"]).lower(),
            }
            if airflow_run:
                tags["airflow_run_id"] = airflow_run

            with mlflow.start_run(run_name=name, tags=tags):
                mlflow.log_params(params)
                mlflow.log_metrics({key: float(value) for key, value in row.items()})
                if name == details["best_model"]:
                    mlflow.log_artifact(str(REPORTS / "model.joblib"))
                    if airflow_run:
                        for filename in ("loan_split.csv", "experiment.json", "model_comparison.csv", "drift_report.csv"):
                            mlflow.log_artifact(str(REPORTS / filename))
                        for directory in ("shap", "policy_robustness"):
                            mlflow.log_artifacts(str(REPORTS / directory), artifact_path=directory)
    print("MLflow experiment is ready", flush=True)


if __name__ == "__main__":
    main()
