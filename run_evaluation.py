"""
CAID evaluation of .caid prediction files: metrics (vectorized_metrics) + ROC / Precision-Recall curves.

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
FIG_FORMATS = ["png"]                     # e.g. ["png", "pdf", "svg"]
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


if __name__ == "__main__":
    main()
