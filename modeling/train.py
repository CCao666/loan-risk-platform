"""Compare one candidate per model family on the same stratified holdout."""

import csv
import json
import os
from contextlib import closing
from io import StringIO
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import joblib
import pandas as pd
import psycopg2
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from modeling.features import INPUT_COLUMNS, make_features, make_preprocessor
from modeling.paths import REPORTS
from modeling.warehouse import MART, encode_recorded_loans

SEED = 42
SAMPLE_SIZE = 500_000
THREADS = int(os.environ.get("LOAN_TRAIN_THREADS", "2"))


def load_sample():
    columns = ("loan_id", "is_default", *INPUT_COLUMNS)
    with closing(psycopg2.connect("")) as conn:
        conn.set_session(isolation_level="REPEATABLE READ")
        with conn, conn.cursor() as cursor:
            # Sample narrow rows first. The snapshot keeps their physical IDs valid
            # until the wide rows are fetched. Neither loan IDs nor row IDs enter the model.
            cursor.execute(f"SELECT ctid::text, is_default FROM {MART} ORDER BY ctid")
            row_ids, labels = zip(*cursor.fetchall())
            if len(row_ids) > SAMPLE_SIZE:
                row_ids, _ = train_test_split(
                    row_ids, train_size=SAMPLE_SIZE, stratify=labels, random_state=SEED,
                )

            cursor.execute("CREATE TEMP TABLE sampled_loans (position integer, row_id tid)")
            with StringIO() as selection:
                csv.writer(selection).writerows(enumerate(row_ids))
                selection.seek(0)
                cursor.copy_expert("COPY sampled_loans FROM STDIN WITH (FORMAT csv)", selection)
            del row_ids, labels

            projection = ", ".join(f"loans.{column}" for column in columns)
            with conn.cursor("loan_sample") as stream:
                stream.execute(f"""
                    SELECT {projection}
                    FROM {MART} AS loans
                    JOIN sampled_loans AS sample ON loans.ctid = sample.row_id
                    ORDER BY sample.position
                """)
                chunks = []
                while rows := stream.fetchmany(50_000):
                    chunks.append(pd.DataFrame.from_records(rows, columns=columns))
    return pd.concat(chunks, ignore_index=True)


def candidate_models():
    boosting = dict(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=THREADS,
    )
    xgb = {**boosting, "tree_method": "hist", "eval_metric": "auc"}
    lgb = {**boosting, "num_leaves": 31, "subsample_freq": 1, "verbosity": -1}
    return [
        ("logistic_regression", "class_weight", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ("random_forest", "class_weight", RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=50,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=THREADS,
        )),
        ("xgboost", "none", XGBClassifier(**xgb)),
        ("lightgbm", "none", LGBMClassifier(**lgb)),
    ]


def score(labels, probabilities):
    predictions = probabilities >= 0.5
    fpr, tpr, _ = roc_curve(labels, probabilities)
    return {
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "ks": (tpr - fpr).max(),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }


def fit_candidates(candidates, x_train, y_train, x_test, y_test):
    for name, strategy, template in candidates:
        model = clone(template)
        print(f"Training {name} ...", flush=True)
        started = perf_counter()
        model.fit(x_train, y_train)
        elapsed = perf_counter() - started
        metrics = score(y_test, model.predict_proba(x_test)[:, 1])
        print(f"  ROC-AUC {metrics['roc_auc']:.6f}, PR-AUC {metrics['pr_auc']:.6f}, KS {metrics['ks']:.6f}")
        yield model, {"model": name, "imbalance_strategy": strategy, **metrics, "fit_seconds": round(elapsed, 2)}


def prepare_experiment():
    path = os.environ.get("LOAN_SPLIT_PATH")
    if path:
        source = Path(path)
        split = pd.read_csv(source, dtype={"loan_id": str})
        train_ids = split.loc[split["split"].eq("train")]
        test_ids = split.loc[split["split"].eq("test")]
        output = REPORTS / "loan_split.csv"
        if source.resolve() != output.resolve():
            copyfile(source, output)

        # The saved pipeline already fit its preprocessor on these exact training IDs.
        fitted = joblib.load(os.environ["LOAN_PREPROCESSOR_MODEL"])
        prep = fitted.steps[-2][1]
        print(f"Encoding the recorded {len(train_ids):,} / {len(test_ids):,} split in batches")
        x_train, y_train = encode_recorded_loans(train_ids, prep)
        x_test, y_test = encode_recorded_loans(test_ids, prep)
        return prep, x_train, y_train, x_test, y_test

    preprocessor = make_preprocessor()
    print(f"Reading a stratified sample of up to {SAMPLE_SIZE:,} loans ...")
    loans = load_sample()
    train, test = train_test_split(loans, test_size=0.2, stratify=loans["is_default"], random_state=SEED)
    del loans
    pd.concat([train[["loan_id"]].assign(split="train"), test[["loan_id"]].assign(split="test")]).to_csv(
        REPORTS / "loan_split.csv", index=False,
    )
    return (
        preprocessor, preprocessor.fit_transform(make_features(train)), train["is_default"].to_numpy(),
        preprocessor.transform(make_features(test)), test["is_default"].to_numpy(),
    )


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    preprocessor, x_train, y_train, x_test, y_test = prepare_experiment()
    print(f"Training loans: {len(y_train):,}; test loans: {len(y_test):,}")
    results = []
    plain_models = {}
    best_model, best_result = None, None
    for model, result in fit_candidates(candidate_models(), x_train, y_train, x_test, y_test):
        results.append(result)
        if result["model"] in {"xgboost", "lightgbm"}:
            plain_models[result["model"]] = model
        if best_result is None or result["roc_auc"] > best_result["roc_auc"]:
            best_model, best_result = model, result

    pipeline = make_pipeline(FunctionTransformer(make_features), preprocessor, best_model)
    joblib.dump(pipeline, REPORTS / "model.joblib")
    joblib.dump(plain_models, REPORTS / "plain_models.joblib")
    pd.DataFrame(results).sort_values("roc_auc", ascending=False).to_csv(
        REPORTS / "model_comparison.csv", index=False,
    )
    metadata = {
        "seed": SEED,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "best_model": best_result["model"],
        "preprocessing": "saved" if os.environ.get("LOAN_SPLIT_PATH") else "fit on training rows",
    }
    (REPORTS / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Best by ROC-AUC: {best_result['model']}")


if __name__ == "__main__":
    main()
