"""
ROC and Precision-Recall curves of CAID prediction files, computed with vectorized_metrics,
so the AUC and APS are the same as in caid_metrics.csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from vectorized_metrics.parsers import parse_reference, parse_prediction
from vectorized_metrics.vectorized_metrics import align_reference_prediction, dataset_curves_and_metrics

# Line styles: your methods are drawn thick, the competitors thinner
MY_METHOD_COLORS = ["#e74c3c", "black", "#8e44ad", "#16a085", "#d35400"]
COMPETITOR_COLORS = list(plt.cm.tab10.colors) + list(plt.cm.Dark2.colors)


def get_curves(reference_file: Path, prediction_file: Path, name: str = None):
    """
    ROC and PR curves of a CAID prediction file, computed as in vectorized_metrics.

    Returns (roc, pr, summary): roc has columns fpr/tpr, pr has columns tpr/ppv
    (recall/precision), summary has aucroc, aucpr, aps and positive_fraction.
    """
    name = name or Path(prediction_file).stem
    ref, accs = parse_reference(str(reference_file))
    pred = parse_prediction(str(prediction_file), accs, name)
    aligned, _ = align_reference_prediction(ref, pred)
    if aligned.empty:
        raise ValueError(f"{Path(prediction_file).name} has no proteins in common with {Path(reference_file).name}")
    roc, pr, _, _, summary = dataset_curves_and_metrics(
        aligned[("ref", "states")].values, aligned[(name, "scores")].values, name)
    roc = roc.droplevel([0, 1], axis=1)       # columns: fpr, tpr
    pr = pr.droplevel([0, 1, 2], axis=1)      # columns: tpr (recall), ppv (precision)
    summary["positive_fraction"] = aligned[("ref", "states")].mean()
    return roc, pr, summary


def plot_curves(curves: dict, title: str, figsize=(12, 5.5)):
    """
    Plot ROC and PR curves side by side.

    Args:
        curves: {name: (roc, pr, summary, style)}, style is a dict of line options (color, lw, ...).
        title: Added to the title of each plot (e.g. the partition).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    for name, (roc, pr, summary, style) in curves.items():
        ax1.plot(roc["fpr"], roc["tpr"], label=f"{name} (AUC={summary['aucroc']:.3f})", **style)
        ax2.plot(pr["tpr"], pr["ppv"], label=f"{name} (APS={summary['aps']:.3f})", **style)

    ax1.plot([0, 1], [0, 1], color="gray", lw=1.5, ls="--", label="Random")
    positive_fraction = next(iter(curves.values()))[2]["positive_fraction"]
    ax2.axhline(positive_fraction, color="gray", lw=1.5, ls="--", label=f"Random ({positive_fraction:.3f})")

    for ax, xlabel, ylabel, curve in [(ax1, "False Positive Rate", "True Positive Rate", "ROC"),
                                      (ax2, "Recall", "Precision", "Precision-Recall")]:
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{curve} curve - {title}", fontsize=13)
        ax.legend(loc="lower right" if ax is ax1 else "upper right", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

    plt.tight_layout()
    return fig


def partition_curves(reference_file: Path, prediction_files: dict) -> dict:
    """
    Curves of all the prediction files on one partition.

    Args:
        reference_file: <partition>.fasta reference.
        prediction_files: {group: [prediction files]}; the group "my_method" is drawn thick.

    Returns {name: (roc, pr, summary, style)}, ready for plot_curves. Files that fail are skipped.
    """
    curves = {}
    n_mine, n_other = 0, 0
    for group, files in prediction_files.items():
        for prediction_file in files:
            name = Path(prediction_file).stem
            try:
                roc, pr, summary = get_curves(reference_file, prediction_file, name)
            except Exception as e:
                print(f"  WARNING: {name} skipped on {Path(reference_file).stem} ({type(e).__name__}: {e})")
                continue
            if group == "my_method":
                style = dict(color=MY_METHOD_COLORS[n_mine % len(MY_METHOD_COLORS)], lw=2.5)
                n_mine += 1
            else:
                style = dict(color=COMPETITOR_COLORS[n_other % len(COMPETITOR_COLORS)], lw=1.3)
                n_other += 1
            curves[name] = (roc, pr, summary, style)
    return curves


def curves_summary(curves: dict, partition: str) -> pd.DataFrame:
    """Table with aucroc, aucpr and aps of each curve."""
    return pd.DataFrame([{"partition": partition, "prediction": name, "aucroc": s["aucroc"],
                          "aucpr": s["aucpr"], "aps": s["aps"]}
                         for name, (_, _, s, _) in curves.items()])
