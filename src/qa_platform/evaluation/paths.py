from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "datasets"
BASELINES = DATASETS / "baselines"
THRESHOLDS = ROOT / "configs" / "eval" / "thresholds.toml"
REPORTS = ROOT / "reports" / "eval"
