# Lending Club approval policy back-test

Snapshot cutoff: 2019-03-31. Mature funded loans: 778,994.
Development: 557,869 through 2015-07. Holdout: 221,125 from 2015-08 to 2016-03.
Policies scanned: 300. Target default rate: 15%.
Champion: FICO ≥ 680. Challenger: FICO ≥ 620, DTI ≤ 35, and DTI ≤ 30 for 60-month loans.

| Holdout policy | Approval rate | Default rate among approved | Approved loans |
|---|---:|---:|---:|
| Champion | 64.00% | 12.47% | 141,511 |
| Challenger | 95.98% | 14.92% | 212,233 |

Offline A/B arms: 110,422 in A and 110,703 in B.

| Metric | A | B | Difference (B − A) | 95% CI | Two-sided p |
|---|---:|---:|---:|---|---:|
| Approval rate | 63.99% | 95.95% | +31.95 pp | [+31.65, +32.26] pp | <0.001 |
| Default rate among approved | 12.53% | 14.84% | +2.31 pp | [+1.99, +2.64] pp | <0.001 |

Development-to-holdout PSI: fico 0.003, dti 0.026, int_rate 0.244.
The exercise uses historically funded loans.
