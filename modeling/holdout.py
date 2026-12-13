"""Reproduce scores for the two plain models on a saved holdout."""

from modeling.features import make_features
from modeling.train import candidate_models, score


def plain_models(saved_pipeline, winner):
    models = {name: model for name, _, model in candidate_models() if name in {"xgboost", "lightgbm"}}
    if winner in models:
        models[winner] = saved_pipeline.steps[-1][1]
    return models


def full_holdout_results(split, loans, saved_pipeline, winner):
    training = split["split"].eq("train")
    test_loans = loans.loc[~training]
    y_train = loans.loc[training, "is_default"]
    models = plain_models(saved_pipeline, winner)
    prep = saved_pipeline.steps[-2][1]
    x_train = prep.transform(make_features(loans.loc[training]))
    x_test = prep.transform(make_features(test_loans))

    metrics = {}
    for name, model in models.items():
        if name != winner:
            print(f"Refitting {name} on the recorded training rows")
            model.fit(x_train, y_train)
        metrics[name] = score(test_loans["is_default"], model.predict_proba(x_test)[:, 1])
        print(f"{name}: ROC-AUC {metrics[name]['roc_auc']:.9f}, PR-AUC {metrics[name]['pr_auc']:.9f}")
    return models, prep, x_test, metrics
