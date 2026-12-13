"""Matched approvals, paired bootstrap intervals, and monthly policy results."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from modeling.paths import REPORTS
from modeling.policy_backtest import (
    AS_OF, DTI_CAP, DTI_CAP_60_MONTH, FICO_FLOOR, LABELS, RULE, load_mature_scores, rule_approval,
)

OUTPUT = REPORTS / "policy_robustness"
FICO_LEVELS = (690, 680, 670, FICO_FLOOR)
POLICIES = (RULE, *LABELS.values())
PAIRS = ((1, 0), (2, 0), (1, 2))
COLORS = ("#246080", "#bc5927", "#586174")
RESAMPLES = 2_000
BOOTSTRAP_SEED = 42


def prepare(test):
    labels = test.is_default.to_numpy()
    rule_masks = np.array([rule_approval(test, fico) for fico in FICO_LEVELS])
    ids = test.loan_id.to_numpy()
    order = [np.lexsort((ids, test[name].to_numpy())) for name in LABELS]
    return labels, rule_masks, order


def matched_counts(prepared, weights):
    labels, rule_masks, model_orders = prepared
    counts = rule_masks @ weights
    weighted_defaults = labels * weights
    defaults = [rule_masks @ weighted_defaults]
    for order in model_orders:
        running_count = weights[order].cumsum()
        running_defaults = weighted_defaults[order].cumsum()
        boundary = np.searchsorted(running_count, counts)
        # The last original loan may appear more than once in a bootstrap draw.
        extra = running_count[boundary] - counts
        defaults.append(running_defaults[boundary] - extra * labels[order[boundary]])
    return counts, np.column_stack(defaults)


def policy_table(counts, defaults, size):
    return pd.DataFrame([
        {
            "fico_floor": fico,
            "policy": policy,
            "eligible_loans": size,
            "approved_loans": int(counts[i]),
            "approval_rate": counts[i] / size,
            "approved_defaults": int(defaults[i, j]),
            "default_rate_approved": defaults[i, j] / counts[i] if counts[i] else np.nan,
        }
        for i, fico in enumerate(FICO_LEVELS)
        for j, policy in enumerate(POLICIES)
    ])


def paired_intervals(prepared, counts, defaults):
    size = len(prepared[0])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    repeated_counts = np.empty((RESAMPLES, len(FICO_LEVELS)), dtype=int)
    repeated_defaults = np.empty((RESAMPLES, len(FICO_LEVELS), len(POLICIES)), dtype=int)
    for i in range(RESAMPLES):
        rows = rng.integers(size, size=size)
        weights = np.bincount(rows, minlength=size)
        repeated_counts[i], repeated_defaults[i] = matched_counts(prepared, weights)

    rows = []
    for candidate, comparator in PAIRS:
        draws = repeated_defaults[:, :, comparator] - repeated_defaults[:, :, candidate]
        rate_draws = 100 * draws / repeated_counts
        loan_low, loan_high = np.quantile(draws, [0.025, 0.975], axis=0)
        rate_low, rate_high = np.quantile(rate_draws, [0.025, 0.975], axis=0)
        fewer = defaults[:, comparator] - defaults[:, candidate]
        for i, fico in enumerate(FICO_LEVELS):
            rows.append({
                "fico_floor": fico,
                "approval_rate": counts[i] / size,
                "policy": POLICIES[candidate],
                "compared_with": POLICIES[comparator],
                "fewer_approved_defaults": int(fewer[i]),
                "defaults_ci_low": loan_low[i],
                "defaults_ci_high": loan_high[i],
                "default_rate_reduction_pp": 100 * fewer[i] / counts[i],
                "reduction_pp_ci_low": rate_low[i],
                "reduction_pp_ci_high": rate_high[i],
            })
    return pd.DataFrame(rows)


def monthly_table(test):
    months = pd.to_datetime(test.issue_date).dt.to_period("M")
    tables = []
    for month, loans in test.groupby(months):
        counts, defaults = matched_counts(prepare(loans), np.ones(len(loans), dtype=int))
        rows = policy_table(counts, defaults, len(loans))
        rows.insert(0, "issue_month", str(month))
        tables.append(rows)
    return pd.concat(tables, ignore_index=True)


def plot_intervals(intervals):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pairs = intervals.groupby(["policy", "compared_with"], sort=False)
    for ((policy, comparator), rows), color, offset in zip(pairs, COLORS, (-0.009, 0, 0.009)):
        x = rows.approval_rate + offset
        ax.vlines(x, rows.reduction_pp_ci_low, rows.reduction_pp_ci_high, color=color, lw=2)
        ax.scatter(x, rows.default_rate_reduction_pp, color=color, label=f"{policy} vs {comparator}")
    ax.axhline(0, color="#606971", lw=1, linestyle="--")
    labels = sorted(intervals.approval_rate.unique())
    ax.set_xticks(labels, [f"{rate:.2%}" for rate in labels])
    ax.set(xlabel="Matched approval rate", ylabel="Reduction in default rate (percentage points)",
           title="Matched approval · paired bootstrap 95% intervals")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "bootstrap_intervals.png", dpi=160)
    plt.close(fig)


def plot_monthly(monthly):
    base = monthly.loc[monthly.fico_floor.eq(FICO_FLOOR)]
    rates = base.pivot(index="issue_month", columns="policy", values="default_rate_approved")
    dates = pd.to_datetime(rates.index)
    fig, (ax, volume) = plt.subplots(
        2, 1, sharex=True, figsize=(11, 6), gridspec_kw={"height_ratios": [3, 1]},
    )
    for policy, color in zip(LABELS.values(), COLORS):
        ax.plot(dates, rates[RULE] - rates[policy], color=color, label=policy, lw=1.6)
    ax.axhline(0, color="#606971", lw=1, linestyle="--")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(ylabel="Default-rate reduction vs rules",
           title="Approval budgets matched within each issue month · FICO floor 620")
    ax.legend()
    rule = base.loc[base.policy.eq(RULE)]
    volume.bar(dates, rule.eligible_loans, width=22, color="#7b8797")
    volume.set(xlabel="Issue month", ylabel="Eligible loans")
    fig.tight_layout()
    fig.savefig(OUTPUT / "monthly_robustness.png", dpi=160)
    plt.close(fig)


def main():
    test, seed, holdout_rows, _ = load_mature_scores()
    print(f"Eligible loans: {len(test):,}; running {RESAMPLES:,} paired bootstrap draws")
    prepared = prepare(test)
    counts, defaults = matched_counts(prepared, np.ones(len(test), dtype=int))
    overall = policy_table(counts, defaults, len(test))
    intervals = paired_intervals(prepared, counts, defaults)
    monthly = monthly_table(test)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    overall.to_csv(OUTPUT / "matched_approval.csv", index=False)
    intervals.to_csv(OUTPUT / "bootstrap_intervals.csv", index=False)
    monthly.to_csv(OUTPUT / "monthly_results.csv", index=False)
    plot_intervals(intervals)
    plot_monthly(monthly)

    metadata = {
        "random_split_seed": seed,
        "total_test_loans": holdout_rows,
        "eligible_test_loans": len(test),
        "maturity_cutoff": AS_OF.date().isoformat(),
        "fico_floors": FICO_LEVELS,
        "dti_cap": DTI_CAP,
        "dti_cap_for_60_month_loans": DTI_CAP_60_MONTH,
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "issue_months": int(monthly.issue_month.nunique()),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(overall.to_string(index=False))
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    main()
