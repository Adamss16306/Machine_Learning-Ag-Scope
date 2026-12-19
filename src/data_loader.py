import pandas as pd


def load_data(file_path):
    raw = pd.read_csv(file_path)

    # Filter data from 2015
    cutoff = pd.Timestamp("2015-01-01", tz="UTC").value // 10**6
    df = raw.loc[raw["timestamp"] >= cutoff].copy()

    # Convert timestamps to UTC datetime
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], unit="ms", utc=True
    )

    # Check original ordering
    originally_sorted = df["timestamp"].is_monotonic_increasing

    # Sort and reset the index
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df, originally_sorted