"""Compare three approval policies on the same mature random holdout loans."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from modeling.features import make_features
from modeling.holdout import plain_models
from modeling.paths import REPORTS
from modeling.warehouse import encode_recorded_loans, iter_recorded_loans
from modeling.train import score

OUTPUT = REPORTS / "policy_backtest"
AS_OF = pd.Timestamp("2019-03-31")
FICO_FLOOR = 620
DTI_CAP = 35
DTI_CAP_60_MONTH = 30
RULE = "FICO / DTI"
LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}


def eligible_loans(test):
    term_end = pd.to_datetime(test.issue_date) + pd.to_timedelta(test.term_months * 30.44, unit="D")
    return (
        term_end.le(AS_OF)
        & test.fico_range_low.between(300, 850)
        & test.dti.between(0, 100)
        & test.is_default.notna()
    )


def rule_approval(test, fico):
    return (
        test.fico_range_low.ge(fico)
        & test.dti.le(DTI_CAP)
        & (test.term_months.ne(60) | test.dti.le(DTI_CAP_60_MONTH))
    )


def rule_curve(test):
    points = []
    for fico in range(FICO_FLOOR, 761, 10):
        approved = test.loc[rule_approval(test, fico)]
        points.append((fico, len(approved), int(approved.is_default.sum())))
    curve = pd.DataFrame(points, columns=["fico_floor", "approved_loans", "approved_defaults"])
    return curve.loc[curve.approved_loans.gt(0)].assign(policy=RULE)


def model_curve(name, test, probabilities, counts):
    ranked = test.assign(probability=probabilities).sort_values(["probability", "loan_id"])
    cumulative_defaults = ranked.is_default.to_numpy().cumsum()
    return pd.DataFrame({
        "policy": LABELS[name],
        "approved_loans": counts,
        "approved_defaults": cumulative_defaults[counts - 1],
    })


def save_plot(curve, comparison):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {RULE: "#586174", "XGBoost": "#246080", "LightGBM": "#bc5927"}
    for name, rows in curve.groupby("policy", sort=False):
        rows = rows.sort_values("approval_rate").drop_duplicates("approved_loans")
        ax.plot(
            rows.approval_rate, rows.default_rate_approved, label=name,
            color=colors[name], marker="." if name == RULE else None,
        )
    target_rate = comparison.approval_rate.iloc[0]
    ax.axvline(target_rate, linestyle=":", color="#a0a0a0", label=f"Matched approval: {target_rate:.2%}")
    for row in comparison.itertuples(index=False):
        ax.scatter(row.approval_rate, row.default_rate_approved, color=colors[row.policy], zorder=4)
    ax.set(
        title="Approval rate vs. default rate on mature held-out loans",
        xlabel="Share of loans approved",
        ylabel="Default rate among approved loans",
        xlim=(0, 1.02),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT / "approval_vs_default.png", dpi=160)
    plt.close(fig)


def load_mature_scores():
    split = pd.read_csv(REPORTS / "loan_split.csv", dtype={"loan_id": str})
    experiment = json.loads((REPORTS / "experiment.json").read_text())
    winner = experiment["best_model"]
    pipeline = joblib.load(REPORTS / "model.joblib")
    prep = pipeline.steps[-2][1]
    saved_pair = REPORTS / "plain_models.joblib"
    models = joblib.load(saved_pair) if saved_pair.is_file() else plain_models(pipeline, winner)

    training = split.split.eq("train")
    for name, model in models.items():
        if not saved_pair.is_file() and name != winner:
            print(f"Refitting {name} on the recorded training rows in batches")
            features, labels = encode_recorded_loans(split.loc[training], prep)
            model.fit(features, labels)
            del features, labels

    print("Scoring the recorded holdout rows in batches")
    predictions = {name: [] for name in models}
    labels = []
    eligible_rows = []
    columns = ["loan_id", "is_default", "issue_date", "fico_range_low", "term_months", "dti"]
    for chunk in iter_recorded_loans(split.loc[~training]):
        x = prep.transform(make_features(chunk))
        keep = eligible_loans(chunk)
        eligible = chunk.loc[keep, columns].copy()
        labels.append(chunk.is_default.to_numpy())
        for name, model in models.items():
            probabilities = model.predict_proba(x)[:, 1]
            predictions[name].append(probabilities)
            eligible[name] = probabilities[keep.to_numpy()]
        eligible_rows.append(eligible)

    metrics = {
        name: score(np.concatenate(labels), np.concatenate(values))
        for name, values in predictions.items()
    }
    for name, values in metrics.items():
        print(f"{name}: ROC-AUC {values['roc_auc']:.9f}, PR-AUC {values['pr_auc']:.9f}")
    test = pd.concat(eligible_rows, ignore_index=True)
    return test, experiment["seed"], int((~training).sum()), metrics


def main():
    test, seed, total_holdout, metrics = load_mature_scores()
    rules = rule_curve(test)
    target = int(rules.loc[rules.fico_floor.eq(FICO_FLOOR), "approved_loans"].iloc[0])
    grid = np.rint(np.linspace(0.01, 1, 100) * len(test)).astype(int)
    counts = np.union1d(grid[grid > 0], rules.approved_loans.to_numpy())
    curves = [rules]
    for name in LABELS:
        curves.append(model_curve(name, test, test[name], counts))

    curve = pd.concat(curves, ignore_index=True)
    curve["fico_floor"] = curve["fico_floor"].astype("Int64")
    curve["approval_rate"] = curve.approved_loans / len(test)
    curve["default_rate_approved"] = curve.approved_defaults / curve.approved_loans
    comparison = (
        curve.loc[curve.approved_loans.eq(target)]
        .drop_duplicates("policy")[["policy", "approved_loans", "approval_rate", "approved_defaults", "default_rate_approved"]]
        .reset_index(drop=True)
    )
    comparison["fewer_defaults_than_rule"] = comparison.approved_defaults.iloc[0] - comparison.approved_defaults

    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT / "matched_approval.csv", index=False)
    curve.to_csv(OUTPUT / "approval_curve.csv", index=False)
    save_plot(curve, comparison)
    summary = {
        "random_split_seed": seed,
        "total_test_loans": total_holdout,
        "eligible_test_loans": len(test),
        "eligible_test_defaults": int(test.is_default.sum()),
        "maturity_cutoff": AS_OF.date().isoformat(),
        "fico_floor": FICO_FLOOR,
        "dti_cap": DTI_CAP,
        "dti_cap_for_60_month_loans": DTI_CAP_60_MONTH,
        "matched_approval_count": target,
        "full_holdout_roc_auc": {name: values["roc_auc"] for name, values in metrics.items()},
        "curve_definition": "Vary the rule's FICO floor with fixed DTI caps, and rank each model by predicted risk.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Eligible random-holdout loans: {len(test):,} / {total_holdout:,}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
