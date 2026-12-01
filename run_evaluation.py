"""
CAID evaluation of .caid prediction files: metrics (vectorized_metrics) + ROC / Precision-Recall curves
+ DeLong test of AUC-ROC (my methods vs the rest).

Usage:
    1. Put your .caid files in data/predictions/my_methods/
       and the competitors' .caid files in data/predictions/competitors/
    2. (Optional) edit the SETTINGS below
    3. python run_evaluation.py

Results are saved in results/ (see README.md).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import pandas as pd

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))  # to import vectorized_metrics and kit_utils from anywhere

from kit_utils.metrics import get_caid_metrics
from kit_utils.curves import partition_curves, plot_curves, curves_summary
from kit_utils.delong import (aligned_scores, auc_confidence_intervals, ci_comparison_matrix,
                              plot_ci_comparison, delong_tests)

# ======================================================================================
# SETTINGS (relative paths are relative to this folder)
# ======================================================================================
REFERENCE_DIR = "data/references"         # reference files: <partition>.fasta
PARTITIONS = None                         # None = every .fasta in REFERENCE_DIR, or e.g. ["binding"]

MY_METHODS_DIR = "data/predictions/my_methods"
MY_METHODS = None                         # None = every .caid in the folder, or e.g. ["method_A", "method_B"]

COMPETITORS_DIR = "data/predictions/competitors"
COMPETITORS = None                        # None = every .caid in the folder, or e.g. ["AlphaFold-binding", "DisoFLAG-PB"]

RESULTS_DIR = "results"

RUN_METRICS = True                        # CAID metrics table -> results/caid_metrics.csv
PLOT_CURVES = True                        # ROC + PR curves -> results/figures/curves_<partition>.png
RUN_DELONG = True                         # DeLong AUC-ROC confidence intervals and tests:
                                          #   results/delong_auc_ci.csv + delong_ci_comparison_<partition>.csv
                                          #   + figures/delong_ci_comparison_<partition>.png (CI matrix)
                                          #   results/delong_tests.csv (p-values, my methods vs the others)
DELONG_ALPHA = 0.05                       # significance level of the DeLong test
DELONG_TOP_N = None                       # None = all methods in the CI matrix figure, or e.g. 10 (top 10 by AUC)
FIG_FORMATS = ["png"]                   # e.g. ["png", "pdf", "svg"]
DPI = 150
# ======================================================================================


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else KIT_DIR / path


def list_caid_files(folder: Path, names=None) -> list:
    """The .caid files of a folder (all of them, or the ones in names, in that order)."""
    if not folder.is_dir():
        print(f"WARNING: folder not found: {folder}")
        return []
    if names is None:
        return sorted(folder.glob("*.caid"))
    files = []
    for name in names:
        file = folder / f"{name}.caid"
        if file.exists():
            files.append(file)
        else:
            print(f"WARNING: {file} not found, skipped")
    return files


def main():
    reference_dir = resolve(REFERENCE_DIR)
    results_dir = resolve(RESULTS_DIR)
    partitions = PARTITIONS or sorted(f.stem for f in reference_dir.glob("*.fasta"))
    if not partitions:
        sys.exit(f"No reference files (*.fasta) in {reference_dir}")

    prediction_files = {
        "my_method": list_caid_files(resolve(MY_METHODS_DIR), MY_METHODS),
        "competitor": list_caid_files(resolve(COMPETITORS_DIR), COMPETITORS),
    }
    if not any(prediction_files.values()):
        sys.exit("No .caid prediction files found. Put them in "
                 f"{resolve(MY_METHODS_DIR)} and/or {resolve(COMPETITORS_DIR)}")

    print(f"Partitions:  {partitions}")
    print(f"My methods:  {[f.stem for f in prediction_files['my_method']]}")
    print(f"Competitors: {[f.stem for f in prediction_files['competitor']]}")
    results_dir.mkdir(parents=True, exist_ok=True)

    if RUN_METRICS:
        print("\n=== CAID METRICS ===")
        metrics = get_caid_metrics(reference_dir, partitions, prediction_files, results_dir)
        columns = ["partition", "metric", "group", "prediction", "aucroc", "aps", "f1s", "mcc", "thr"]
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(metrics[[c for c in columns if c in metrics]]
                  .sort_values(["partition", "metric", "aucroc"], ascending=[True, True, False])
                  .to_string(index=False))
        print(f"Saved: {results_dir / 'caid_metrics.csv'}")

    if PLOT_CURVES:
        print("\n=== ROC / PR CURVES ===")
        figures_dir = results_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        summaries = []
        for partition in partitions:
            curves = partition_curves(reference_dir / f"{partition}.fasta", prediction_files)
            if not curves:
                print(f"[{partition}] no curves to plot")
                continue
            fig = plot_curves(curves, partition)
            for fmt in FIG_FORMATS:
                fig.savefig(figures_dir / f"curves_{partition}.{fmt}", dpi=DPI, bbox_inches="tight")
            plt.close(fig)
            summaries.append(curves_summary(curves, partition))
            print(f"[{partition}] saved {figures_dir / f'curves_{partition}'} ({', '.join(FIG_FORMATS)})")
        if summaries:
            pd.concat(summaries).to_csv(results_dir / "curves_summary.csv", index=False)
            print(f"Saved: {results_dir / 'curves_summary.csv'}")

    if RUN_DELONG:
        print("\n=== DELONG (AUC-ROC) ===")
        figures_dir = results_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        my_methods = [f.stem for f in prediction_files["my_method"]]
        ci_tables, tables = [], []
        for partition in partitions:
            states, scores, groups = aligned_scores(reference_dir / f"{partition}.fasta", prediction_files)

            # AUC confidence intervals of every method + matrix comparing them
            auc_table = auc_confidence_intervals(states, scores, groups, partition)
            if auc_table.empty:
                print(f"[{partition}] no methods to compare")
                continue
            ci_tables.append(auc_table)
            comparisons = ci_comparison_matrix(auc_table)
            comparisons.to_csv(results_dir / f"delong_ci_comparison_{partition}.csv")
            fig = plot_ci_comparison(comparisons, partition, top_n=DELONG_TOP_N, my_methods=my_methods)
            for fmt in FIG_FORMATS:
                fig.savefig(figures_dir / f"delong_ci_comparison_{partition}.{fmt}", dpi=DPI, bbox_inches="tight")
            plt.close(fig)
            print(f"[{partition}] saved {results_dir / f'delong_ci_comparison_{partition}.csv'} "
                  f"and {figures_dir / f'delong_ci_comparison_{partition}'} ({', '.join(FIG_FORMATS)})")

            # Paired DeLong test: my methods vs the others
            table = delong_tests(states, scores, groups, partition, alpha=DELONG_ALPHA)
            if table.empty:
                print(f"[{partition}] no pairs for the DeLong test (needs at least one file in my_methods)")
                continue
            tables.append(table)

        if ci_tables:
            auc_ci = pd.concat(ci_tables, ignore_index=True)
            auc_ci.to_csv(results_dir / "delong_auc_ci.csv", index=False)
            print("\nAUC-ROC with 95% DeLong confidence intervals:")
            print(auc_ci.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
            print(f"Saved: {results_dir / 'delong_auc_ci.csv'}")
        if tables:
            print("\nPaired DeLong tests:")
            delong = pd.concat(tables, ignore_index=True)
            delong.to_csv(results_dir / "delong_tests.csv", index=False)
            columns = ["partition", "method_1", "method_2", "n_residues", "auc_1", "auc_2",
                       "auc_diff", "p_value", "significant"]
            with pd.option_context("display.width", 200, "display.max_rows", 500):
                print(delong[columns].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
            print(f"Saved: {results_dir / 'delong_tests.csv'}")


if __name__ == "__main__":
    main()
