# CAID evaluation kit

Self-contained toolkit to evaluate `.caid` prediction files against CAID references:

- **CAID metrics** (AUC-ROC, AUC-PR, APS, F1, MCC, ...) computed with
  [vectorized_metrics](https://github.com/BioComputingUP/CAID), the official CAID assessment code
  (a copy is included in `vectorized_metrics/`; nothing else needs to be installed).
- **ROC and Precision-Recall curves** of your methods vs. the CAID competitors, computed with the
  same code, so the AUC/APS in the plots match the metrics table.
- **DeLong** analysis of AUC-ROC: 95% confidence interval of every method, a matrix comparing those intervals,
  and a paired DeLong test of each of your methods vs every other method.

## Folder layout

```
caid_eval_kit/
├── run_evaluation.py          # MAIN SCRIPT: metrics + curves + DeLong test (settings at the top)
├── plot_curves.ipynb          # same curves, interactively
├── environment.yml            # conda environment
├── requirements.txt           # same dependencies, for pip
├── data/
│   ├── references/            # reference files: <partition>.fasta (CAID3 binding and binding_idr included)
│   └── predictions/
│       ├── my_methods/        # <- put YOUR .caid files here
│       └── competitors/       # <- put the competitors' .caid files here
├── results/                   # outputs (created by the script)
├── kit_utils/                 # helper code (metrics.py, curves.py, delong.py)
└── vectorized_metrics/        # CAID assessment code
```

## Quick start

1. Clone the repository:
   ```bash
   git clone https://github.com/sofiaaduarte/caid_eval_kit.git
   cd caid_eval_kit
   ```
2. Create and activate the conda environment (defined in `environment.yml`):
   ```bash
   conda env create -f environment.yml
   conda activate caid_eval_kit
   ```
   Without conda: `pip install -r requirements.txt` (Python ≥ 3.8).
3. Copy the prediction files:
   - your methods → `data/predictions/my_methods/`
   - competitors → `data/predictions/competitors/`

   One file per method. **The file name (without `.caid`) is the name shown in the tables and plots**,
   e.g. `MyMethod.caid` → `MyMethod`.
4. (Optional) Edit the `SETTINGS` block at the top of `run_evaluation.py`, e.g. to evaluate only some
   partitions or only some competitors. By default it uses every `.fasta` reference and every `.caid` file.
5. Run:
   ```bash
   python run_evaluation.py
   ```

For the interactive version, open `plot_curves.ipynb` from the `caid_eval_kit` folder (with the
`caid_eval_kit` environment as kernel) and run all cells.

The `.caid` files and the contents of `results/` are ignored by git (see `.gitignore`), so your
predictions and outputs are not committed by accident.

## Settings (`run_evaluation.py`)

| Variable          | Default                         | Meaning                                                        |
|-------------------|---------------------------------|----------------------------------------------------------------|
| `REFERENCE_DIR`   | `data/references`               | Folder with the references (`<partition>.fasta`)               |
| `PARTITIONS`      | `None`                          | `None` = every `.fasta` in `REFERENCE_DIR`, or e.g. `["binding"]` |
| `MY_METHODS_DIR`  | `data/predictions/my_methods`   | Folder with your `.caid` files                                 |
| `MY_METHODS`      | `None`                          | `None` = all files, or a list of names (file names without `.caid`) |
| `COMPETITORS_DIR` | `data/predictions/competitors`  | Folder with the competitors' `.caid` files                     |
| `COMPETITORS`     | `None`                          | `None` = all files, or e.g. `["AlphaFold-binding", "DisoFLAG-PB"]` |
| `RESULTS_DIR`     | `results`                       | Output folder                                                  |
| `RUN_METRICS`     | `True`                          | Compute the CAID metrics table                                 |
| `PLOT_CURVES`     | `True`                          | Plot the ROC + PR curves                                       |
| `RUN_DELONG`      | `True`                          | DeLong AUC-ROC confidence intervals, CI matrix and tests       |
| `DELONG_ALPHA`    | `0.05`                          | Significance level of the DeLong test                          |
| `DELONG_TOP_N`    | `None`                          | `None` = all methods in the CI matrix figure, or e.g. `10` (top 10 by AUC) |
| `FIG_FORMATS`     | `["png"]`                       | Figure formats, e.g. `["png", "pdf"]`                          |

Relative paths are relative to the `caid_eval_kit` folder, so the script can be run from anywhere.
Absolute paths also work (e.g. if the competitors' predictions are somewhere else).

## Outputs (`results/`)

| File                                       | Content                                                             |
|--------------------------------------------|---------------------------------------------------------------------|
| `caid_metrics.csv`                         | One row per partition × threshold (`metric`) × method               |
| `curves_summary.csv`                       | `aucroc`, `aucpr`, `aps` of each curve                              |
| `figures/curves_<partition>.png`           | ROC (left) and Precision-Recall (right) curves                      |
| `delong_auc_ci.csv`                        | AUC-ROC and 95% DeLong confidence interval of each method           |
| `delong_ci_comparison_<partition>.csv`     | Matrix comparing the confidence intervals (0 / 1 / 2, see below)    |
| `figures/delong_ci_comparison_<partition>.png` | Heatmap of that matrix                                          |
| `delong_tests.csv`                         | DeLong test of AUC-ROC, one row per pair of methods                 |
| `caid_metrics/<partition>/<method>/`       | Raw vectorized_metrics output                                       |

Columns of `caid_metrics.csv`:

- `metric`: threshold used for the threshold-dependent metrics
  - `default`: the method's own threshold (taken from the binary states in the `.caid` file; 0.5 if they are missing)
  - `f1s`: the threshold that maximizes F1 on that partition (as in the CAID papers)
- `group`: `my_method` or `competitor`
- `aucroc`, `aucpr`, `aps`: threshold-independent (same value for both `metric` rows)
- `bac` balanced accuracy, `f1s` F1, `f05`/`f2s` F-beta, `mcc` Matthews corr. coef., `tpr` recall,
  `tnr` specificity, `ppv` precision, `npv`, `fpr`, `fnr`, `csi`, `inf`, `mk`, `fom`, `thr` threshold.

DeLong confidence intervals (`delong_auc_ci.csv`, `delong_ci_comparison_<partition>.*`):

- AUC-ROC and 95% DeLong CI of every method on all the residues it predicts (same AUC as `caid_metrics.csv`).
- The CI matrix (same as `boxplot_delong_confidence_intervals` in `vectorized_metrics/delong.py`) has the
  methods sorted by AUC (best first); cell [row, column] is `2` (green) if the CI of the row is entirely above
  the CI of the column, `0` (red) if entirely below, `1` (gray) if they overlap. Your methods are in bold.

DeLong test (`delong_tests.csv`):

- Each of your methods (`method_1`) is compared with every other method (`method_2`): the competitors and
  your other methods. The test is paired, so each pair is evaluated only on the residues that **both**
  methods predict (`n_residues`); if their coverage differs, `auc_1`/`auc_2` can differ slightly from
  `caid_metrics.csv`.
- Columns: `auc_1`, `auc_2` with their 95% DeLong confidence intervals (`*_ci_low`, `*_ci_high`),
  `auc_diff` = `auc_1 - auc_2`, two-sided `p_value` (and `log10_p_value`), `significant` (`p_value < DELONG_ALPHA`).
- Code: `kit_utils/delong.py` (uses `vectorized_metrics/delong.py`).

## File formats

**Prediction (`.caid`)** – standard CAID format: a header line `>ID` per protein, followed by one line per
residue with *position, residue, score* and, optionally, *binary state* (tab-separated):

```
>DP03914
1	M	0.740	1
2	Q	0.717	1
3	A	0.326	0
...
```

**Reference (`<partition>.fasta`)** – three lines per protein: ID, sequence and labels
(`1` positive, `0` negative, `-` not evaluated):

```
>DP03914
MQARREELLAKK...
000011111---...
```

The included references are the CAID3 binding partitions (`binding.fasta` and `binding_idr.fasta`).
To evaluate another partition, add its `.fasta` to `data/references/` (or point `REFERENCE_DIR` to
another folder).

## Notes / troubleshooting

- The protein IDs in the `.caid` files must be the same as in the references. Only proteins present in
  the reference are evaluated; proteins whose sequence length does not match the reference are dropped.
- If a file cannot be evaluated on a partition (e.g. no proteins in common), it is skipped with a
  `WARNING` and the rest are evaluated normally.
- Scores are rounded to 3 decimals, as in CAID.
- `binding` and `binding_idr` contain the same proteins, only the labels differ, so the same `.caid`
  file is used for both.
