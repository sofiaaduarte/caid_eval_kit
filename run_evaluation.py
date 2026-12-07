"""
CAID evaluation of .caid prediction files: metrics (vectorized_metrics) + ROC / Precision-Recall curves
+ DeLong test of AUC-ROC (my methods vs the rest).

Usage:
    1. Put your .caid files in data/predictions/my_methods/
       and the competitors' .caid files in data/predictions/competitors/
    2. (Optional) edit the settings in config.yaml
    3. python run_evaluation.py                          (settings from config.yaml)
       python run_evaluation.py --config my_config.yaml  (settings from another file)

Results are saved in the results_dir of the settings (see README.md).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import pandas as pd

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))  # to import vectorized_metrics and kit_utils from anywhere

from kit_utils.config import load_settings, resolve, save_settings
from kit_utils.metrics import get_caid_metrics
from kit_utils.curves import partition_curves, plot_curves, curves_summary
from kit_utils.delong import (aligned_scores, auc_confidence_intervals, ci_comparison_matrix,
                              plot_ci_comparison, delong_tests)


def parse_args():
    parser = argparse.ArgumentParser(description="CAID evaluation of .caid prediction files")
    parser.add_argument("-c", "--config", type=Path, default=KIT_DIR / "config.yaml",
                        help="YAML file with the settings (default: config.yaml in the caid_eval_kit folder)")
    return parser.parse_args()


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
    config_file = parse_args().config
    try:
        cfg = load_settings(config_file)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"ERROR in the settings: {e}")
    if cfg.per_protein_metrics and not cfg.run_metrics:
        print("WARNING: per_protein_metrics needs run_metrics: true, so it is ignored")

    reference_dir = resolve(cfg.reference_dir)
    results_dir = resolve(cfg.results_dir)
    partitions = cfg.partitions or sorted(f.stem for f in reference_dir.glob("*.fasta"))
    if not partitions:
        sys.exit(f"No reference files (*.fasta) in {reference_dir}")

    prediction_files = {
        "my_method": list_caid_files(resolve(cfg.my_methods_dir), cfg.my_methods),
        "competitor": list_caid_files(resolve(cfg.competitors_dir), cfg.competitors),
    }
    if not any(prediction_files.values()):
        sys.exit("No .caid prediction files found. Put them in "
                 f"{resolve(cfg.my_methods_dir)} and/or {resolve(cfg.competitors_dir)}")

    print(f"Config:      {config_file}")
    print(f"Partitions:  {partitions}")
    print(f"My methods:  {[f.stem for f in prediction_files['my_method']]}")
    print(f"Competitors: {[f.stem for f in prediction_files['competitor']]}")
    results_dir.mkdir(parents=True, exist_ok=True)
    save_settings(cfg, results_dir / "config_used.yaml")  # record of the settings of this run

    if cfg.run_metrics:
        print("\n=== CAID METRICS ===")
        metrics, per_protein = get_caid_metrics(reference_dir, partitions, prediction_files, results_dir,
                                                per_protein=cfg.per_protein_metrics)
        columns = ["partition", "metric", "group", "prediction", "aucroc", "aps", "f1s", "mcc", "thr"]
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(metrics[[c for c in columns if c in metrics]]
                  .sort_values(["partition", "metric", "aucroc"], ascending=[True, True, False])
                  .to_string(index=False))
        print(f"Saved: {results_dir / 'caid_metrics.csv'}")
        if per_protein is not None:
            print(f"Saved: {results_dir / 'caid_metrics_per_protein.csv'} "
                  f"({per_protein['protein'].nunique()} proteins, {len(per_protein)} rows)")

    if cfg.plot_curves:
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
            for fmt in cfg.fig_formats:
                fig.savefig(figures_dir / f"curves_{partition}.{fmt}", dpi=cfg.dpi, bbox_inches="tight")
            plt.close(fig)
            summaries.append(curves_summary(curves, partition))
            print(f"[{partition}] saved {figures_dir / f'curves_{partition}'} ({', '.join(cfg.fig_formats)})")
        if summaries:
            pd.concat(summaries).to_csv(results_dir / "curves_summary.csv", index=False)
            print(f"Saved: {results_dir / 'curves_summary.csv'}")

    if cfg.run_delong:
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
            fig = plot_ci_comparison(comparisons, partition, top_n=cfg.delong_top_n, my_methods=my_methods)
            for fmt in cfg.fig_formats:
                fig.savefig(figures_dir / f"delong_ci_comparison_{partition}.{fmt}", dpi=cfg.dpi, bbox_inches="tight")
            plt.close(fig)
            print(f"[{partition}] saved {results_dir / f'delong_ci_comparison_{partition}.csv'} "
                  f"and {figures_dir / f'delong_ci_comparison_{partition}'} ({', '.join(cfg.fig_formats)})")

            # Paired DeLong test: my methods vs the others
            table = delong_tests(states, scores, groups, partition, alpha=cfg.delong_alpha)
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
