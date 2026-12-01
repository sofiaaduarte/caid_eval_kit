"""
DeLong test of AUC-ROC: each of "my methods" vs every other method, on one partition.

The test is paired, so each pair of methods is compared on the residues that both of them
predict (after the same reference/prediction alignment used by vectorized_metrics).
The AUC and p-value computations are in vectorized_metrics/delong.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vectorized_metrics.delong import delong_confidence, delong_roc_test
from vectorized_metrics.parsers import parse_reference, parse_prediction
from vectorized_metrics.vectorized_metrics import align_reference_prediction


def aligned_scores(reference_file: Path, prediction_files: dict):
    """
    Align every prediction file to the reference.

    Returns (states, scores, groups):
        states: reference labels (0/1) indexed by (protein, position)
        scores: {name: scores indexed by (protein, position)}, only the evaluated residues
        groups: {name: group}
    Files that fail (e.g. no proteins in common) are skipped with a warning.
    """
    ref, accs = parse_reference(str(reference_file))
    states = pd.DataFrame(ref)[("ref", "states")].dropna()
    scores, groups = {}, {}
    for group, files in prediction_files.items():
        for prediction_file in files:
            name = Path(prediction_file).stem
            try:
                pred = parse_prediction(str(prediction_file), accs, name)
                aligned, _ = align_reference_prediction(ref, pred)
                if aligned.empty:
                    raise ValueError("no proteins in common with the reference")
            except Exception as e:
                print(f"  WARNING: {name} skipped on {Path(reference_file).stem} ({type(e).__name__}: {e})")
                continue
            scores[name] = aligned[(name, "scores")].astype(float)
            groups[name] = group
    return states, scores, groups


def delong_pair(y_true: np.ndarray, scores_1: np.ndarray, scores_2: np.ndarray, confidence: float = 0.95) -> dict:
    """AUCs (with confidence intervals) of two methods and the DeLong p-value of their difference."""
    auc_1, _, ci_1 = delong_confidence(y_true, scores_1, confidence=confidence)
    auc_2, _, ci_2 = delong_confidence(y_true, scores_2, confidence=confidence)
    with np.errstate(divide="ignore", invalid="ignore"):
        log10_p = float(np.ravel(delong_roc_test(y_true, scores_1, scores_2))[0])
    if np.isnan(log10_p):  # identical predictions (zero variance of the difference)
        log10_p = 0.0
    return {"auc_1": auc_1, "auc_1_ci_low": ci_1[0], "auc_1_ci_high": ci_1[1],
            "auc_2": auc_2, "auc_2_ci_low": ci_2[0], "auc_2_ci_high": ci_2[1],
            "auc_diff": auc_1 - auc_2, "p_value": 10 ** log10_p, "log10_p_value": log10_p}


def auc_confidence_intervals(states: pd.Series, scores: dict, groups: dict, partition: str,
                             confidence: float = 0.95) -> pd.DataFrame:
    """
    AUC-ROC and DeLong confidence interval of each method, on all the residues it predicts
    (so the AUC is the same as in caid_metrics.csv). Sorted by AUC, best first.
    """
    rows = []
    for name, s in scores.items():
        y_true = states.loc[s.index].to_numpy()
        if len(np.unique(y_true)) < 2:
            print(f"  WARNING: {name} skipped on {partition} (only one class in its residues)")
            continue
        auc, _, ci = delong_confidence(y_true, s.to_numpy(), confidence=confidence)
        rows.append({"partition": partition, "prediction": name, "group": groups[name],
                     "n_residues": len(y_true), "auc": auc, "ci_low": ci[0], "ci_high": ci[1]})
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("auc", ascending=False, ignore_index=True)
    return table


def ci_comparison_matrix(auc_table: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the confidence intervals of every pair of methods (as boxplot_delong_confidence_intervals
    in vectorized_metrics/delong.py). Rows/columns are ordered by AUC (best first). Value of [row, col]:
        0 if the CI of row is entirely below the CI of col (row worse)
        1 if the CIs overlap (and on the diagonal)
        2 if the CI of row is entirely above the CI of col (row better)
    """
    names = auc_table["prediction"].tolist()
    low, high = auc_table["ci_low"].to_numpy(), auc_table["ci_high"].to_numpy()
    comparisons = np.ones((len(names), len(names)), dtype=int)
    comparisons[high[:, None] < low[None, :]] = 0
    comparisons[low[:, None] > high[None, :]] = 2
    np.fill_diagonal(comparisons, 1)
    return pd.DataFrame(comparisons, index=names, columns=names)


def plot_ci_comparison(comparisons: pd.DataFrame, partition: str, top_n: int = None,
                       my_methods: list = ()):
    """
    Heatmap of the CI comparison matrix (red: row worse, gray: overlap, green: row better),
    same as boxplot_delong_confidence_intervals. Your methods are shown in bold.
    """
    from matplotlib.colors import ListedColormap

    if top_n is not None:
        comparisons = comparisons.iloc[:top_n, :top_n]
    n = len(comparisons)
    size = 0.6 * n + 4  # the figure grows with the number of methods, so the labels stay readable
    fig, ax = plt.subplots(figsize=(size, size))
    cmap = ListedColormap(["#fa2f2f", "#d9d9d9", "#3eba3a"])
    ax.imshow(comparisons.to_numpy(), cmap=cmap, vmin=0, vmax=2)
    # grid lines between cells and the diagonal
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="gray", linewidth=1)
    ax.tick_params(which="minor", length=0)
    ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color="gray", linewidth=2)

    names = comparisons.index.tolist()
    ax.set_xticks(range(n), names, rotation=90, fontsize=14)
    ax.set_yticks(range(n), names, fontsize=14)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        if label.get_text() in my_methods:
            label.set_fontweight("bold")
    plt.tight_layout()
    return fig


def delong_tests(states: pd.Series, scores: dict, groups: dict, partition: str,
                 confidence: float = 0.95, alpha: float = 0.05) -> pd.DataFrame:
    """
    DeLong test of each "my_method" vs every other method (competitors and the other my methods).
    Inputs come from aligned_scores().

    Returns one row per pair, with the AUC-ROC (and confidence interval) of both methods on the
    residues they have in common, their difference and the two-sided p-value.
    """
    mine = [n for n, g in groups.items() if g == "my_method"]
    rows, done = [], set()
    for name_1 in mine:
        for name_2 in scores:
            if name_2 == name_1 or frozenset((name_1, name_2)) in done:
                continue
            done.add(frozenset((name_1, name_2)))
            common = scores[name_1].index.intersection(scores[name_2].index).intersection(states.index)
            y_true = states.loc[common].to_numpy()
            if len(np.unique(y_true)) < 2:
                print(f"  WARNING: {name_1} vs {name_2} skipped on {partition} (only one class in the common residues)")
                continue
            row = {"partition": partition, "method_1": name_1, "method_2": name_2,
                   "group_2": groups[name_2], "n_residues": len(common), "n_positives": int(y_true.sum())}
            row.update(delong_pair(y_true, scores[name_1].loc[common].to_numpy(),
                                   scores[name_2].loc[common].to_numpy(), confidence))
            row["significant"] = row["p_value"] < alpha
            rows.append(row)
    return pd.DataFrame(rows)

