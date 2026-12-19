from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd


def inspect_data(df):
    print("\n===== Data Inspection =====")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nDuplicate Timestamps:")
    print(df["timestamp"].duplicated().sum())

    print("\nDescriptive Statistics:")
    print(df.describe())

    print("\nDate Range:")
    print("Start:", df["timestamp"].min())
    print("End:", df["timestamp"].max())


def validate_data(df):
    required_columns = [
        "timestamp", "open", "high",
        "low", "close", "volume"
    ]

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    invalid_ohlc = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
        | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )

    print("\n===== Data Validation =====")
    print("Invalid OHLC rows:", invalid_ohlc.sum())
    print("Negative volume rows:", (df["volume"] < 0).sum())

    if df.empty:
        raise ValueError("Dataset is empty.")

    if invalid_ohlc.any():
        raise ValueError("Invalid OHLC values detected.")

    if (df["volume"] < 0).any():
        raise ValueError("Negative volume detected.")


def clean_data(df):
    df = df.copy()

    # Remove identical rows
    df = df.drop_duplicates()

    # Check remaining duplicate timestamps
    if df["timestamp"].duplicated().any():
        raise ValueError("Conflicting duplicate timestamps detected.")

    # Check missing values
    if df.isnull().any().any():
        raise ValueError("Missing values detected.")

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df
def make_preprocessor(numeric, categorical):
    """Create transformations fitted later inside each training pipeline."""

    numeric_pipeline = Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy="constant",
                fill_value="__MISSING__",
                keep_empty_features=True,
            ),
        ),
        (
            "encode",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    # Only the listed predictors are passed to the model.
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(numeric)),
            ("categorical", categorical_pipeline, list(categorical)),
        ],
        remainder="drop",
    )