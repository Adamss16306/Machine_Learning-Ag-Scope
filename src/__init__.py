from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"

with CONFIG_PATH.open(encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

DATA_PATH = ROOT / config["data"]["path"]
FEATURE_DATA = ROOT / config["data"]["feature_path"]
HORIZONS = tuple(config["targets"]["horizons"])
