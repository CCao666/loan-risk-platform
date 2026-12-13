"""Compare Tree SHAP for plain XGBoost and LightGBM on one holdout sample."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from modeling.features import CATEGORICAL, make_features
from modeling.holdout import full_holdout_results
from modeling.paths import REPORTS
from modeling.train import SEED, score
from modeling.warehouse import read_recorded_loans

OUTPUT = REPORTS / "shap"
SAMPLE_ROWS = 1_000
MODEL_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}


def tree_shap(model, data):
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(data)
    if isinstance(values, list):
        return values[1]
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def grouped_importance(values, names):
    # Sum signed contributions within each one-hot group before taking absolute values.
    by_input = [next((col for col in CATEGORICAL if name.startswith(col + "_")), name) for name in names]
    contributions = pd.DataFrame(values.T, index=by_input).groupby(level=0).sum()
    return contributions.abs().mean(axis=1)


def write_plots(comparison, model_values, data, names):
    for model, values in model_values.items():
        shap.summary_plot(values, data, feature_names=names, max_display=15, show=False)
        plt.title(f"{MODEL_LABELS[model]} · SHAP on the shared test sample")
        plt.savefig(OUTPUT / f"{model}_shap.png", dpi=150, bbox_inches="tight")
        plt.close()

    top = comparison.assign(peak=comparison[list(MODEL_LABELS)].max(axis=1))
    top = top.nlargest(12, "peak").sort_values("peak")
    ax = top[list(MODEL_LABELS)].rename(columns=MODEL_LABELS).plot.barh(
        figsize=(8, 6), color=["#246080", "#c26a2c"], width=0.76,
    )
    ax.set_xlabel("Mean absolute SHAP value (log-odds)")
    ax.set_ylabel("")
    ax.set_title("What drives the two models' loan scores?")
    ax.get_figure().tight_layout()
    ax.get_figure().savefig(OUTPUT / "feature_comparison.png", dpi=160)
    plt.close(ax.get_figure())


def main():
    np.random.seed(SEED)
    split = pd.read_csv(REPORTS / "loan_split.csv", dtype={"loan_id": str})
    winner = json.loads((REPORTS / "experiment.json").read_text())["best_model"]
    pipeline = joblib.load(REPORTS / "model.joblib")
    test_split = split.loc[split["split"].eq("test")]
    saved_pair = REPORTS / "plain_models.joblib"
    if saved_pair.is_file():
        models = joblib.load(saved_pair)
        prep = pipeline.steps[-2][1]
        loans = read_recorded_loans(test_split)
        x_test = prep.transform(make_features(loans))
        metrics = {
            name: score(loans["is_default"], model.predict_proba(x_test)[:, 1])
            for name, model in models.items()
        }
    else:
        loans = read_recorded_loans(split)
        models, prep, x_test, metrics = full_holdout_results(split, loans, pipeline, winner)

    test_ids = test_split["loan_id"].reset_index(drop=True)
    sample = test_ids.sample(n=min(SAMPLE_ROWS, len(test_ids)), random_state=SEED)
    data = x_test[sample.index]
    if hasattr(data, "toarray"):
        data = data.toarray()
    names = list(prep.get_feature_names_out())
    model_values = {name: tree_shap(model, data) for name, model in models.items()}
    comparison = pd.DataFrame({
        name: grouped_importance(values, names) for name, values in model_values.items()
    })
    metrics_reference = pd.read_csv(REPORTS / "model_comparison.csv").set_index("model")
    for name in models:
        for metric in ("roc_auc", "pr_auc"):
            np.testing.assert_allclose(metrics[name][metric], metrics_reference.loc[name, metric], atol=1e-8)

    ranks = comparison.rank(ascending=False, method="min").astype(int).add_suffix("_rank")
    top_ten = {
        name: list(comparison[name].nlargest(10).index) for name in MODEL_LABELS
    }
    overlap = set(top_ten["xgboost"]) & set(top_ten["lightgbm"])
    summary = {
        "sample_rows": len(sample),
        "seed": SEED,
        "holdout_metrics": metrics,
        "spearman_rank_correlation": comparison.corr(method="spearman").loc["xgboost", "lightgbm"],
        "top_10": top_ten,
        "shared_top_10": [feature for feature in top_ten["xgboost"] if feature in overlap],
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison.join(ranks).sort_values("xgboost_rank").to_csv(OUTPUT / "feature_comparison.csv", index_label="feature")
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_plots(comparison, model_values, data, names)
    print(f"Shared top 10: {len(overlap)}/10; rank correlation: {summary['spearman_rank_correlation']:.3f}")


if __name__ == "__main__":
    main()
