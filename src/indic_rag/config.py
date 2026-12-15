from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str = "base") -> dict:
    path = ROOT / "configs" / f"{name}.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)