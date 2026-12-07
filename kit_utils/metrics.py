"""
CAID metrics with vectorized_metrics (the official CAID assessment code).

Each prediction file is evaluated in its own vectorized_metrics call, so a file that fails
(e.g. no proteins in common with the reference) is skipped without stopping the others.
"""
import logging
from pathlib import Path

import pandas as pd

from vectorized_metrics.vectorized_metrics import bvaluation

# Thresholds reported by vectorized_metrics:
#   default: threshold of the method (from the binary states in the .caid file, 0.5 if missing)
#   f1s:     threshold that maximizes F1 on that partition
METRIC_NAMES = ("default", "f1s")


def run_assessment(reference_file: Path, prediction_file: Path, output_dir: Path,
                   per_protein: bool = False) -> None:
    """Run the CAID assessment (dataset-level and, optionally, per-protein metrics) of one prediction file."""
    bvaluation(
        reference_file,
        [prediction_file],
        outpath=output_dir,
        dataset=True,
        bootstrap=False,      # no bootstrap confidence intervals
        target=per_protein,   # per-protein metrics -> all.target.<metric>.metrics.csv
        accs_to_read=None,
        summary_only=True,    # only the summary files all.<dataset|target>.<metric>.metrics.csv
    )


def read_summary(output_dir: Path, partition: str, level: str = "dataset") -> pd.DataFrame:
    """
    Read the summary metrics written by vectorized_metrics for one partition.

    level: "dataset" (one row per prediction) or "target" (one row per prediction and protein).
    """
    frames = []
    for metric_name in METRIC_NAMES:
        metrics_file = output_dir / f"{partition}.analysis.all.{level}.{metric_name}.metrics.csv"
        if not metrics_file.exists():
            continue  # e.g. "default" is missing if the threshold could not be computed
        if level == "target":
            frame = pd.read_csv(metrics_file, index_col=[0, 1]).rename_axis(["prediction", "protein"])
        else:
            frame = pd.read_csv(metrics_file, index_col=0).rename_axis("prediction")
        frame = frame.reset_index()
        frame.insert(0, "metric", metric_name)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No {level} metrics files in {output_dir}")
    return pd.concat(frames, ignore_index=True)


def get_caid_metrics(reference_dir: Path, partitions: list, prediction_files: dict,
                     results_dir: Path, per_protein: bool = False):
    """
    Compute the CAID metrics of every prediction file on every partition.

    Args:
        reference_dir: Folder with the reference files (<partition>.fasta).
        partitions: Partitions to evaluate (names of the reference files, without .fasta).
        prediction_files: {group: [prediction files]}, e.g. {"my_method": [...], "competitor": [...]}.
        results_dir: Folder where the results are saved.
        per_protein: Also compute the metrics of every protein (vectorized_metrics target=True).

    Returns (metrics, per_protein_metrics):
        metrics: one row per (partition, metric, prediction), also saved to results_dir/caid_metrics.csv.
        per_protein_metrics: one row per (partition, metric, prediction, protein), also saved to
            results_dir/caid_metrics_per_protein.csv; None if per_protein is False.
    The raw vectorized_metrics outputs are kept in results_dir/caid_metrics/<partition>/<prediction>/.
    """
    results_dir = Path(results_dir)
    frames, protein_frames = [], []

    for partition in partitions:
        reference_file = Path(reference_dir) / f"{partition}.fasta"
        if not reference_file.exists():
            raise FileNotFoundError(f"Missing reference file: {reference_file}")

        for group, files in prediction_files.items():
            for prediction_file in files:
                name = Path(prediction_file).stem
                print(f"[{partition}] {name}")
                output_dir = results_dir / "caid_metrics" / partition / name
                output_dir.mkdir(parents=True, exist_ok=True)
                try:
                    run_assessment(reference_file, Path(prediction_file), output_dir, per_protein)
                    frame = read_summary(output_dir, partition)
                    protein_frame = read_summary(output_dir, partition, "target") if per_protein else None
                except Exception as e:  # keep going with the other files
                    logging.warning(f"[{partition}] {name} skipped: {type(e).__name__}: {e}")
                    print(f"  WARNING: {name} skipped on {partition} ({type(e).__name__}: {e})")
                    continue
                for table, store in ((frame, frames), (protein_frame, protein_frames)):
                    if table is not None:
                        table.insert(0, "partition", partition)
                        table.insert(2, "group", group)
                        store.append(table)

    if not frames:
        raise RuntimeError("No prediction file could be evaluated")
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(results_dir / "caid_metrics.csv", index=False)
    per_protein_metrics = None
    if per_protein:
        per_protein_metrics = pd.concat(protein_frames, ignore_index=True)
        per_protein_metrics.to_csv(results_dir / "caid_metrics_per_protein.csv", index=False)
    return metrics, per_protein_metrics
