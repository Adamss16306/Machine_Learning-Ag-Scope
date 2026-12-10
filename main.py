from src.data_loader import load_data
from src.preprocessing import inspect_data, validate_data, clean_data


def main():

    # 1. Data Loading
    df, originally_sorted = load_data(
        "data/raw/XAGUSD_H4.csv"
    )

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


if __name__ == "__main__":
    main()