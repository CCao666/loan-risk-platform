"""Compare Lending Club feature distributions before and after 2015."""

from contextlib import closing

import numpy as np
import pandas as pd
import psycopg2

from modeling.features import CATEGORICAL, INPUT_COLUMNS, NUMERIC, make_features
from modeling.paths import REPORTS

REFERENCE_YEAR = 2015


def read_cohorts():
    columns = (*INPUT_COLUMNS, "issue_year")
    reference = []
    current = []
    with closing(psycopg2.connect("")) as conn, conn, conn.cursor("drift_rows") as cursor:
        cursor.execute(f"SELECT {', '.join(columns)} FROM analytics.fct_loan_features")
        while rows := cursor.fetchmany(50_000):
            loans = pd.DataFrame.from_records(rows, columns=columns)
            features = make_features(loans)
            older = loans["issue_year"].le(REFERENCE_YEAR)
            reference.append(features.loc[older])
            current.append(features.loc[~older])
    return pd.concat(reference, ignore_index=True), pd.concat(current, ignore_index=True)


def population_stability(older_shares, newer_shares):
    older = np.clip(older_shares, 1e-6, None)
    newer = np.clip(newer_shares, 1e-6, None)
    return np.sum((newer - older) * np.log(newer / older))


def numeric_psi(reference, current):
    older = reference.dropna().to_numpy()
    newer = current.dropna().to_numpy()
    if not older.size or not newer.size:
        return np.nan

    edges = np.unique(np.quantile(older, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        return 0.0

    edges[0], edges[-1] = -np.inf, np.inf
    older_counts, _ = np.histogram(older, edges)
    newer_counts, _ = np.histogram(newer, edges)
    return population_stability(older_counts / older.size, newer_counts / newer.size)


def categorical_psi(reference, current):
    older = reference.fillna("missing").value_counts(normalize=True)
    newer = current.fillna("missing").value_counts(normalize=True)
    older, newer = older.align(newer, fill_value=0)
    return population_stability(older.to_numpy(), newer.to_numpy())


def status(psi):
    if np.isnan(psi):
        return "no data"
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate"
    return "significant"


def main():
    reference, current = read_cohorts()
    rows = [
        (name, "numeric", numeric_psi(reference[name], current[name])) for name in NUMERIC
    ] + [
        (name, "categorical", categorical_psi(reference[name], current[name]))
        for name in CATEGORICAL
    ]
    report = pd.DataFrame(rows, columns=["feature", "type", "psi"]).sort_values("psi", ascending=False)
    report["status"] = report["psi"].map(status)

    REPORTS.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORTS / "drift_report.csv", index=False)
    cohort_summary = (
        f"Reference: loans issued up to {REFERENCE_YEAR} ({len(reference):,} loans). "
        f"Current: loans issued after {REFERENCE_YEAR} ({len(current):,} loans)."
    )
    lines = [
        "# Data drift report (PSI)", "", cohort_summary, "",
        "| feature | type | PSI | status |", "|---|---|---|---|",
    ]
    lines.extend(
        f"| {row.feature} | {row.type} | {row.psi:.3f} | {row.status} |"
        for row in report.itertuples(index=False)
    )
    (REPORTS / "drift_report.md").write_text("\n".join(lines) + "\n")
    print(cohort_summary)
    print(report["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
