"""Estimate LGD with the training mean and EAD with linear regression.

Run from the project root with the modeling dependencies installed:
    python -m modeling.lgd_ead --max-rows 50000

Omit --max-rows to use all available records. The saved loan split is reused.
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = ["funded_amnt", "term", "int_rate", "annual_inc", "dti", "fico_range_low"]
CATEGORICAL = ["grade", "purpose"]
FEATURES = NUMERIC + CATEGORICAL
OUTCOMES = ["total_rec_prncp", "recoveries", "collection_recovery_fee"]
CHARGED_OFF = {"Charged Off", "Does not meet the credit policy. Status:Charged Off"}


def load_labels(source, split_path, max_rows, *, include_issue_date=False):
    split = pd.read_csv(split_path, dtype={"loan_id": str}).set_index("loan_id")["split"]
    columns = ["id", "loan_status", *FEATURES, *OUTCOMES]
    if include_issue_date:
        columns.append("issue_d")
    chunks = []
    with pd.read_csv(source, usecols=columns, dtype={"id": str}, low_memory=False,
                     chunksize=100_000, nrows=max_rows) as reader:
        for chunk in reader:
            eligible = chunk["loan_status"].isin(CHARGED_OFF) & chunk["id"].isin(split.index)
            chunks.append(chunk.loc[eligible].copy())
    if not chunks:
        raise ValueError("The CSV contains no loan records.")

    loans = pd.concat(chunks, ignore_index=True)
    loans["split"] = loans["id"].map(split)
    loans = loans.dropna(subset=["funded_amnt", *OUTCOMES]).copy()
    # Snapshot data supports a principal-balance proxy, without a default-date balance.
    loans["ead_proxy"] = loans["funded_amnt"] - loans["total_rec_prncp"]
    loans = loans.loc[loans["ead_proxy"].gt(0) & loans["ead_proxy"].le(loans["funded_amnt"])].copy()
    recovery = loans["recoveries"] - loans["collection_recovery_fee"]
    loans["ead_rate"] = loans["ead_proxy"] / loans["funded_amnt"]
    loans["lgd_proxy"] = (1 - recovery / loans["ead_proxy"]).clip(0, 1)
    return loans


def feature_frame(loans):
    features = loans[FEATURES].copy()
    features["term"] = features["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    features["int_rate"] = pd.to_numeric(features["int_rate"].astype(str).str.rstrip("%"), errors="coerce")
    return features


def pipeline(estimator):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    preprocessor = ColumnTransformer([("numeric", numeric, NUMERIC), ("category", categorical, CATEGORICAL)])
    return make_pipeline(preprocessor, estimator)


def fit(train):
    return {
        "lgd_rate": float(train["lgd_proxy"].mean()),
        "ead_rate": pipeline(LinearRegression()).fit(feature_frame(train), train["ead_rate"]),
    }


def predict(loans, models):
    """Score a frame containing only the origination features listed in FEATURES."""
    x = feature_frame(loans)
    ead_rate = models["ead_rate"].predict(x).clip(0, 1)
    return pd.DataFrame({
        "lgd_rate": models["lgd_rate"],
        "ead_rate": ead_rate,
        "ead_usd": ead_rate * x["funded_amnt"],
    }, index=loans.index)


def metrics(train, test, scores):
    lgd_error = scores["lgd_rate"] - test["lgd_proxy"]
    return {
        "train_loans": len(train),
        "test_loans": len(test),
        "lgd_rate": scores["lgd_rate"].iloc[0],
        "lgd_mae": lgd_error.abs().mean(),
        "lgd_bias": lgd_error.mean(),
        "ead_rate_mae": mean_absolute_error(test["ead_rate"], scores["ead_rate"]),
        "ead_rate_baseline_mae": (test["ead_rate"] - train["ead_rate"].mean()).abs().mean(),
        "ead_rate_r2": r2_score(test["ead_rate"], scores["ead_rate"]),
        "ead_mae_usd": mean_absolute_error(test["ead_proxy"], scores["ead_usd"]),
        "ead_baseline_mae_usd": (
            test["ead_proxy"] - test["funded_amnt"] * train["ead_rate"].mean()
        ).abs().mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/accepted_2007_to_2018Q4.csv.gz"))
    parser.add_argument("--split", type=Path, default=Path("reports/loan_split.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/experiments/lgd_ead_simple"))
    parser.add_argument("--max-rows", type=int, help="Read only the first N source records for a local check.")
    args = parser.parse_args()

    loans = load_labels(args.csv, args.split, args.max_rows)
    train = loans.loc[loans["split"].eq("train")]
    test = loans.loc[loans["split"].eq("test")]
    if train.empty or len(test) < 2:
        raise ValueError("At least one eligible training loan and two eligible test loans are required.")
    models = fit(train)
    result = {"source_row_limit": args.max_rows, **metrics(train, test, predict(test, models))}
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, args.output / "models.joblib")
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
