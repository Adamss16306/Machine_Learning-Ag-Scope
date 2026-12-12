import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from src import DATA_PATH, FEATURE_DATA
from src.data_loader import load_data
from src.feature_engineering import build_features
from src.preprocessing import clean_data, inspect_data, validate_data
from src.target_engineering import add_targets


def main():

    # 1. Data Loading
    df, originally_sorted = load_data(DATA_PATH)

    print("Data loaded successfully!")
    print("Originally sorted:", originally_sorted)

    # 2. Data Inspection
    inspect_data(df)

    # 3. Data Validation
    validate_data(df)

    # 4. Data Cleaning
    df = clean_data(df)

    # 5. Display cleaned data
    print("\n===== Cleaned Data =====")
    print(df.head())
    print("Final shape:", df.shape)


def run_features():
    bars, _ = load_data(DATA_PATH)
    validate_data(bars)
    bars = clean_data(bars)
    features = build_features(bars)
    if features.empty:
        raise ValueError("Feature generation requires at least 37 usable bars.")
    dataset = add_targets(features, bars)

    FEATURE_DATA.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FEATURE_DATA.parent) as temporary_directory:
        temporary_file = Path(temporary_directory) / FEATURE_DATA.name
        dataset.to_csv(temporary_file, index=False)
        temporary_file.replace(FEATURE_DATA)
    print(f"Saved {len(dataset):,} feature rows to {FEATURE_DATA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an Ag-Scope project stage.")
    parser.add_argument("stage", nargs="?", choices=("quality", "features"), default="quality")
    if parser.parse_args().stage == "features":
        run_features()
    else:
        main()
