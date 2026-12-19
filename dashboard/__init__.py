from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "dashboard.yaml"

with CONFIG_PATH.open(encoding="utf-8") as config_file:
    CONFIG = yaml.safe_load(config_file)


def project_path(key):
    relative = Path(CONFIG["paths"][key])
    if relative.is_absolute():
        raise ValueError(f"Configuration path must be relative: {key}")
    resolved = (ROOT / relative).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Configuration path must stay inside the project: {key}")
    return resolved


def utc_date(key):
    return pd.Timestamp(CONFIG["project"][key], tz="UTC")


DATA_PATH = project_path("raw_data")
CLEAN = project_path("cleaned_data")
FEATURE_DATA = project_path("feature_data")
OUT = project_path("results")
MODELS_DIR = project_path("saved_models")

SETTINGS = CONFIG["project"]
SEED = int(SETTINGS["seed"])
FAST_MODE = bool(SETTINGS["fast_mode"])
ROLL_MONTHS = int(SETTINGS["rolling_months"])
N_JOBS = int(SETTINGS["n_jobs"])
HORIZONS = tuple(int(days) for days in SETTINGS["horizons_days"])
START = utc_date("data_start")
FIRST_TEST = utc_date("first_test")
FINAL_TEST = utc_date("final_test")
END_TEST = utc_date("test_end_exclusive")

DATA_END = utc_date("data_end_exclusive")
