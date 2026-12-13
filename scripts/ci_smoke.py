"""Smoke-test the pipeline in a disposable warehouse seeded with synthetic loans."""

import csv
import os
import subprocess
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from uuid import uuid4

SIZE = 1_200
MODELS = {"logistic_regression", "random_forest", "xgboost", "lightgbm"}
MONTHS = ("Jan-2013", "Jul-2014", "Feb-2015", "Oct-2015", "Jan-2016", "Feb-2016")


def synthetic_loans():
    rng = Random(42)
    for number in range(1, SIZE + 1):
        fico = rng.randrange(640, 791)
        dti = rng.randrange(4, 43)
        term = rng.choice((36, 36, 60))
        amount = 100 * rng.randrange(40, 251)
        grade = rng.choice("ABCDE")
        default = rng.random() < 0.12 + (720 - fico) / 1_500 + dti / 400
        yield {
            "id": f"synthetic-{number}", "loan_amnt": amount, "term": f"{term} months",
            "int_rate": f"{rng.uniform(6, 22):.2f}%", "installment": round(amount * 1.2 / term, 2),
            "grade": grade, "sub_grade": grade + "1", "emp_length": rng.choice(("2 years", "10+ years")),
            "home_ownership": rng.choice(("RENT", "MORTGAGE")), "annual_inc": rng.randrange(30_000, 180_001),
            "verification_status": rng.choice(("Verified", "Not Verified")),
            "issue_d": rng.choice(MONTHS), "loan_status": "Charged Off" if default else "Fully Paid",
            "purpose": rng.choice(("debt_consolidation", "credit_card")), "addr_state": rng.choice(("MA", "NY", "TX")),
            "dti": dti, "delinq_2yrs": rng.randrange(3), "earliest_cr_line": f"Jan-{rng.randrange(1985, 2010)}",
            "fico_range_low": fico, "fico_range_high": fico + 4, "inq_last_6mths": rng.randrange(4),
            "open_acc": rng.randrange(4, 25), "pub_rec": rng.randrange(2), "revol_bal": rng.randrange(500, 25_000),
            "revol_util": f"{rng.randrange(15, 91)}%", "total_acc": rng.randrange(25, 60),
            "application_type": rng.choice(("Individual", "Joint App")), "mort_acc": rng.randrange(5),
            "pub_rec_bankruptcies": rng.randrange(2),
        }


def verify(output):
    with (output / "model_comparison.csv").open(newline="") as source:
        models = [row["model"] for row in csv.DictReader(source)]
    if len(models) != len(MODELS) or set(models) != MODELS:
        raise RuntimeError(f"Expected four model families, got: {models}")

    required = (
        "loan_split.csv", "model.joblib", "plain_models.joblib", "experiment.json",
        "shap/feature_comparison.png", "shap/xgboost_shap.png", "shap/lightgbm_shap.png",
        "drift_report.csv", "policy_robustness/matched_approval.csv",
        "policy_robustness/bootstrap_intervals.csv", "policy_robustness/bootstrap_intervals.png",
        "policy_robustness/monthly_results.csv", "policy_robustness/monthly_robustness.png",
    )
    for name in required:
        path = output / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing output: {path}")


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    project = f"loan-risk-ci-{uuid4().hex[:10]}"
    compose = ["docker", "compose", "-p", project]
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".ci-", dir=raw) as directory:
            fixture = Path(directory) / "loans.csv"
            rows = list(synthetic_loans())
            with fixture.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            subprocess.run([
                *compose, "run", "--build", "--rm",
                "-e", f"LOANS_CSV=/data/{fixture.parent.name}/{fixture.name}",
                "data", "python", "-u", "ingestion/load.py",
            ], check=True)
        command = ["bash", "run_pipeline.sh", "--fresh-split"]
        output = None
        with subprocess.Popen(
            command, env={**os.environ, "COMPOSE_PROJECT_NAME": project},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as pipeline:
            for line in pipeline.stdout:
                print(line, end="", flush=True)
                if line.startswith("Experiment output: "):
                    output = Path(line.removeprefix("Experiment output: ").strip())
            if code := pipeline.wait():
                raise subprocess.CalledProcessError(code, command)
        if output is None:
            raise RuntimeError("The pipeline did not print its report directory")
        verify(output)
        print(f"Verified four models and reports from {SIZE:,} synthetic loans: {output}", flush=True)
    finally:
        subprocess.run([*compose, "down", "--volumes"], check=False)


if __name__ == "__main__":
    main()
