"""Run the complete pipeline on an isolated sample of the local warehouse."""

import collections
import csv
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def psql(compose, query):
    return compose + ["exec", "-T", "db", "psql", "-XAt", "-v", "ON_ERROR_STOP=1",
                      "-U", "loans", "-d", "loans", "-c", query]


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    for filename in ("loan_split.csv", "model.joblib"):
        artifact = Path("reports") / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise FileNotFoundError(f"Missing saved experiment input: {artifact}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S%f")
    smoke_name = f"loan-risk-platform-smoke-{stamp}"
    smoke = ["docker", "compose", "-p", smoke_name]
    root = ["docker", "compose"]
    input_dir = Path("reports/experiments") / f"smoke-input-{stamp}"
    input_dir.mkdir(parents=True)
    split_path = input_dir / "loan_split.csv"

    started = False
    try:
        with tempfile.TemporaryDirectory(prefix=".smoke-", dir="data/raw") as directory:
            raw_path = Path(directory) / "loans.csv"
            with raw_path.open("w") as destination:
                subprocess.run(psql(root, """
                    COPY (
                        SELECT * FROM raw.lending_club_loans
                        TABLESAMPLE SYSTEM (0.5) REPEATABLE (42)
                        LIMIT 12000
                    ) TO STDOUT WITH (FORMAT csv, HEADER)
                """), stdout=destination, check=True)
            with raw_path.open(newline="") as source:
                raw = list(csv.DictReader(source))
            assert 1000 <= len(raw) <= 12000, len(raw)
            sampled_ids = {(row["id"] or "").strip() for row in raw}
            with Path("reports/loan_split.csv").open(newline="") as source:
                subset = [row for row in csv.DictReader(source) if row["loan_id"] in sampled_ids]
            counts = dict(collections.Counter(row["split"] for row in subset))
            assert counts["train"] >= 500 and counts["test"] >= 150, counts
            with split_path.open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=["loan_id", "split"])
                writer.writeheader()
                writer.writerows(subset)

            print(f"Isolated Docker project: {smoke_name}", flush=True)
            print(f"Sampled raw rows: {len(raw)}; saved split subset: {counts}", flush=True)
            raw_source = "/data/" + raw_path.parent.name + "/" + raw_path.name
            started = True
            subprocess.run(smoke + [
                "run", "--build", "--rm", "-e", f"LOANS_CSV={raw_source}",
                "data", "python", "-u", "ingestion/load.py",
            ], check=True)

        output = None
        with subprocess.Popen(
            ["bash", "run_pipeline.sh", str(split_path)],
            env={**os.environ, "COMPOSE_PROJECT_NAME": smoke_name},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("Experiment output: "):
                    output = Path(line.strip().split(": ", 1)[1])
                    (input_dir / "output_path.txt").write_text(str(output) + "\n")
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, process.args)

        assert output
        raw_count, mature_count, defaults = map(
            int, subprocess.check_output(psql(smoke, """
            SELECT (SELECT count(*) FROM raw.lending_club_loans), count(*), sum(is_default)
            FROM analytics.fct_loan_features;
            """), text=True).strip().split("|"),
        )
        assert raw_count == len(raw) and 0 < mature_count <= raw_count
        with (output / "model_comparison.csv").open() as source:
            models = {row["model"]: float(row["roc_auc"]) for row in csv.DictReader(source)}
        assert set(models) == {"logistic_regression", "random_forest", "xgboost", "lightgbm"}
        assert (output / "loan_split.csv").read_bytes() == split_path.read_bytes()
        training = json.loads((output / "experiment.json").read_text())
        assert training["train_rows"] == counts["train"] and training["test_rows"] == counts["test"]
        with (output / "drift_report.csv").open() as source:
            assert len(list(csv.DictReader(source))) == 26
        with (output / "policy_robustness/matched_approval.csv").open() as source:
            assert len(list(csv.DictReader(source))) == 12
        required = [
            "model.joblib", "plain_models.joblib", "experiment.json", "model_comparison.csv",
            "shap/summary.json", "shap/feature_comparison.csv", "shap/feature_comparison.png",
            "shap/xgboost_shap.png", "shap/lightgbm_shap.png", "drift_report.csv", "drift_report.md",
            "policy_robustness/bootstrap_intervals.csv", "policy_robustness/bootstrap_intervals.png",
            "policy_robustness/monthly_results.csv", "policy_robustness/monthly_robustness.png",
        ]
        for name in required:
            assert (output / name).stat().st_size > 0, name
        state = {
            "compose_project": smoke_name,
            "raw_rows": raw_count,
            "feature_rows": mature_count,
            "feature_defaults": defaults,
            "split_rows": counts,
            "models": models,
            "reports_dir": str(output),
            "verified_outputs": required,
        }
        (output / "smoke_validation.json").write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps(state, indent=2), flush=True)
    finally:
        if started:
            subprocess.run(smoke + ["stop", "db"], check=True)


if __name__ == "__main__":
    main()
