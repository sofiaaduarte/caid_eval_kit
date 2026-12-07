"""
Settings of the evaluation, read from a YAML file (config.yaml by default).

Every setting has a default (the Settings class below), so a YAML file only needs the settings that change.
Relative paths are relative to the caid_eval_kit folder.
"""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import yaml

KIT_DIR = Path(__file__).resolve().parent.parent

# Settings that are lists of names: a single name is also accepted (e.g. "partitions: binding")
LIST_SETTINGS = ("partitions", "my_methods", "competitors", "fig_formats")


@dataclass
class Settings:
    # Input
    reference_dir: str = "data/references"              # reference files: <partition>.fasta
    partitions: Optional[List[str]] = None              # None = every .fasta in reference_dir
    my_methods_dir: str = "data/predictions/my_methods"
    my_methods: Optional[List[str]] = None              # None = every .caid in my_methods_dir
    competitors_dir: str = "data/predictions/competitors"
    competitors: Optional[List[str]] = None             # None = every .caid in competitors_dir
    # Output
    results_dir: str = "results"
    # What to run
    run_metrics: bool = True
    per_protein_metrics: bool = False
    plot_curves: bool = True
    run_delong: bool = True
    delong_alpha: float = 0.05
    delong_top_n: Optional[int] = None
    # Figures
    fig_formats: List[str] = field(default_factory=lambda: ["png"])
    dpi: int = 150


def resolve(path) -> Path:
    """A path from the settings: relative paths are relative to the caid_eval_kit folder."""
    path = Path(path)
    return path if path.is_absolute() else KIT_DIR / path


def load_settings(config_file) -> Settings:
    """Read the settings from a YAML file; missing settings take their default value."""
    config_file = Path(config_file)
    if not config_file.is_file():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    with open(config_file) as f:
        values = yaml.safe_load(f) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{config_file} must contain 'setting: value' lines")

    valid = [f.name for f in fields(Settings)]
    unknown = sorted(set(values) - set(valid))
    if unknown:
        raise ValueError(f"Unknown setting(s) in {config_file}: {unknown}\nValid settings: {valid}")

    for name in LIST_SETTINGS:
        value = values.get(name)
        if value is not None:
            # names as text, even if YAML reads them as numbers (e.g. a method called 2024)
            values[name] = [str(v) for v in (value if isinstance(value, list) else [value])]
    return Settings(**values)


def save_settings(settings: Settings, file) -> None:
    """Save the settings used in a run (with the defaults filled in)."""
    with open(file, "w") as f:
        yaml.safe_dump(asdict(settings), f, sort_keys=False)
