# DeLong test of AUC-ROC

> This document and the code in `kit_utils/delong.py` were written with the help of Claude (Anthropic's AI assistant, through Claude Code). The DeLong statistics in `vectorized_metrics/delong.py` are adapted from the Netflix VMAF repository (see [References](#references)).

This kit uses the DeLong method for two separate things:

1. **A confidence interval for each method's AUC-ROC** on its own residues (`delong_auc_ci.csv`, `delong_ci_comparison_<partition>.csv`, and the CI matrix figure).
2. **A paired test between two methods** that asks whether their AUC-ROCs differ (`delong_tests.csv`).

Both run when `RUN_DELONG = True` in `run_evaluation.py`, once per partition (each `<partition>.fasta` in `REFERENCE_DIR`).

---

## 1. Short answers

**Is the test paired / pairwise?**
Yes, in both senses:

- It is a **paired** test. Both methods are scored on the same residues, so the test accounts for the correlation between their AUCs.
- It is run **pairwise**: each of *my methods* is compared with every other method (the competitors and the other *my methods*). Every unordered pair is tested once. Two competitors are never compared with each other.

**Are all residues compared, even if a method has no predictions for some proteins?**
No. For each pair, the test uses only the **intersection** of residues that both methods predict and that have a 0/1 label in the reference. A protein missing from either method is left out of that pair's comparison. It is not counted as a wrong prediction or filled with a default score. So:

- `n_residues` in `delong_tests.csv` can change from one pair to the next.
- `auc_1` for the same method can change between rows, because it is recomputed on each pair's common residues. It matches the AUC in `caid_metrics.csv` only when the other method covers everything the first one covers.

Example from `results/all_nox` (`disorder_nox`, 204 reference proteins):

| pair | n_residues | auc_1 (emb2dis_esm2) |
|---|---|---|
| emb2dis_esm2 vs flDPnn3a (full coverage) | 99 977 | 0.8608 |
| emb2dis_esm2 vs DisoFLAG-IDR | 86 102 | 0.8565 |
| emb2dis_esm2 vs ESMDisPred-1 | 63 242 | 0.8731 |

ESMDisPred-1 predicts only about 63% of the residues. On that subset, emb2dis_esm2's AUC rises from 0.861 to 0.873. Read each p-value as "on the residues both methods predict", not "on the whole partition".

The **confidence intervals** (part 2 below) work differently. They are **not** paired. Each method's interval is computed on all the residues **that method** predicts, so it matches `caid_metrics.csv`. When coverage differs, two intervals in the CI matrix can come from different residue sets.

---

## 2. Data preparation (shared by both analyses)

`kit_utils/delong.py::aligned_scores(reference_file, prediction_files)`

1. **Reference.** `parse_reference` reads `<partition>.fasta`. Each residue is keyed by `(protein, position)` and gets a state: `'1' → 1`, `'0' → 0`, `'-'` (or anything else) `→ NaN`. Residues with NaN states are dropped (`states.dropna()`), so `-` positions are never evaluated.
2. **Predictions.** `parse_prediction` reads each `.caid` file and keeps only proteins whose accession is in the reference. Scores are rounded to 3 decimals, which is the vectorized_metrics default. If a file has no scores, its binary states are used as scores.
3. **Alignment.** `align_reference_prediction` (from vectorized_metrics, the code CAID uses) merges the reference and the prediction:
   - It removes proteins whose predicted length differs from the reference length.
   - It drops (`dropna`) every residue without a prediction, which includes every residue of a protein missing from the file.
4. If a file shares no proteins with the reference, a warning is printed and the file is skipped for that partition.

The result is one score series per method, indexed by `(protein, position)`, holding only the residues that method can be evaluated on. CAID's `bvaluation` follows the same rule, so missing proteins are handled the same way as in `caid_metrics.csv`.

---

## 3. Per-method AUC and confidence interval (unpaired)

`auc_confidence_intervals(states, scores, groups, partition, confidence=0.95)`

For each method:

- `y_true` is the reference labels on **that method's** residues.
- `delong_confidence` returns the AUC, its DeLong variance, and a normal-approximation interval `AUC ± z_{1-α/2} · sqrt(Var)`. Values above 1 are clipped to 1.
- The method is skipped if its residues contain only one class.

Output: `delong_auc_ci.csv`, sorted by AUC (best first), with columns `partition, prediction, group, n_residues, auc, ci_low, ci_high`.

### CI comparison matrix

`ci_comparison_matrix(auc_table)` / `plot_ci_comparison(...)`

Rows and columns are the methods, sorted by AUC. Cell `[row, col]` is:

| value | meaning | colour |
|---|---|---|
| 0 | row's CI is entirely **below** col's CI (row worse) | red |
| 1 | CIs overlap, or diagonal | grey |
| 2 | row's CI is entirely **above** col's CI (row better) | green |

This is the same scheme as `boxplot_delong_confidence_intervals` in `vectorized_metrics/delong.py`. *My methods* appear in bold. `DELONG_TOP_N` limits the figure to the top N methods.

**This is a visual summary, not a hypothesis test.** Two intervals that don't overlap do imply a difference. But overlapping intervals do **not** mean "no difference": checking for overlap is conservative and ignores the pairing. For a formal comparison, use the paired test below.

---

## 4. Paired DeLong test (pairwise)

`delong_tests(states, scores, groups, partition, confidence=0.95, alpha=0.05)`

### Which pairs are tested

```
for method_1 in my_methods:
    for method_2 in all methods (competitors + my methods):
        skip if same method or pair already tested
```

With *k* of my methods and *c* competitors, that gives `k·c + k(k-1)/2` tests per partition.

### Residues used in each pair

```python
common = scores[m1].index ∩ scores[m2].index ∩ states.index
```

That is the residues predicted by **both** methods (after the alignment in §2) that have a 0/1 label. A pair is skipped with a warning if `common` contains only one class.

### Statistic

The test follows DeLong et al. (1988), using the fast algorithm of Sun & Xu (2014) (`fastDeLong` in `vectorized_metrics/delong.py`):

1. Residues are sorted so that the *m* positives come first and the *n* negatives follow.
2. For each method *r*, it computes the **midranks** of the scores in three sets: the positives alone (`tx`), the negatives alone (`ty`), and all residues together (`tz`). Midranks handle tied scores.
3. AUC:
   `AUC_r = ( Σ_{i∈pos} tz_r[i] ) / (m·n) − (m+1)/(2n)`
   This equals the Mann–Whitney U statistic divided by `m·n`, so ties count as ½.
4. Structural components:
   - `V10_r[i] = (tz_r[i] − tx_r[i]) / n` for each positive *i*
   - `V01_r[j] = 1 − (tz_r[j] − ty_r[j]) / m` for each negative *j*
5. Covariance matrix of the two AUCs:
   `S = Cov(V10)/m + Cov(V01)/n` (2×2)
6. Test statistic, using contrast `L = [1, −1]`:
   `z = |AUC_1 − AUC_2| / sqrt(L · S · Lᵀ)`
7. Two-sided p-value: `p = 2 · (1 − Φ(z))`. It is computed in log10 (`log10_p_value`) so that very small p-values do not underflow.

**Edge case:** when both methods give identical scores, the variance of the difference is 0 and the code returns NaN. In that case `log10_p` is set to 0, which means `p = 1`.

The AUCs and 95% CIs reported in each row (`auc_1`, `auc_1_ci_*`, `auc_2`, `auc_2_ci_*`) are recomputed with `delong_confidence` on the pair's `common` residues.

### Output: `delong_tests.csv`

| column | description |
|---|---|
| `partition` | reference partition |
| `method_1` | one of *my methods* |
| `method_2` | the method it is compared with |
| `group_2` | `my_method` or `competitor` |
| `n_residues` | number of common residues used |
| `n_positives` | positive residues among them |
| `auc_1`, `auc_1_ci_low`, `auc_1_ci_high` | AUC and DeLong CI of method_1 **on the common residues** |
| `auc_2`, `auc_2_ci_low`, `auc_2_ci_high` | same for method_2 |
| `auc_diff` | `auc_1 − auc_2` (positive means method_1 is better) |
| `p_value`, `log10_p_value` | two-sided DeLong p-value |
| `significant` | `p_value < DELONG_ALPHA` (default 0.05) |

---

## 5. Caveats when interpreting results

- **Coverage changes the comparison set.** Each pair is evaluated on its own residue subset. A method that skips "hard" proteins can look better on the common subset. Check `n_residues` against the full partition. To compare every method on the same residues, restrict the analysis to proteins that all methods predict, for example by filtering the reference.
- **Residues are not independent.** DeLong assumes independent samples. Residues within a protein are strongly correlated, so with about 10⁵ residues the standard errors are too small and the p-values are too optimistic. Very small AUC differences (around 0.002–0.005) can come out "significant". Report `auc_diff` alongside p. A protein-level bootstrap gives more conservative intervals.
- **No multiple-testing correction.** Each partition runs many tests. If you need a family-wise error rate, apply Bonferroni or Holm (or a FDR correction) to `p_value`.
- **CI overlap is not a test.** See §3.
- **Precision.** Midranks are stored as `float32` (as in the original implementation). That is enough for these dataset sizes, but AUCs may differ from other implementations in the last decimals.

---

## 6. Where the code is

| file | content |
|---|---|
| `vectorized_metrics/delong.py` | `compute_midrank`, `fastDeLong`, `calc_pvalue`, `delong_roc_test`, `delong_roc_variance`, `delong_confidence` (adapted from Netflix VMAF) |
| `kit_utils/delong.py` | alignment (`aligned_scores`), per-method CIs, CI matrix and figure, pairwise tests (`delong_tests`) |
| `run_evaluation.py` | settings (`RUN_DELONG`, `DELONG_ALPHA`, `DELONG_TOP_N`) and the loop over partitions that writes the outputs |

---

## References

- DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*, 44(3), 837–845.
- Sun, X., & Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 1389–1393.
- Netflix VMAF, `python/vmaf/core/` (source of the original `fastDeLong` Python implementation): https://github.com/Netflix/vmaf
