"""Data registration: validate the dataset stored in the repository data folder.

Checks that the CSV exists, that every expected column is present,
and prints a summary of the registered dataset.
Run from the repository root:  python src/validate_data.py
"""

import os
import sys

import pandas as pd

DATA_PATH = os.path.join("data", "tourism.csv")

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main():
    # 1. The dataset must be registered in the data folder of the repository
    if not os.path.exists(DATA_PATH):
        sys.exit(f"VALIDATION FAILED: dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # 2. Every expected column must be present
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_columns:
        sys.exit(f"VALIDATION FAILED: missing columns {missing_columns}")

    # 3. The target must be binary
    target_values = set(df["ProdTaken"].dropna().unique())
    if not target_values.issubset({0, 1}):
        sys.exit(f"VALIDATION FAILED: unexpected ProdTaken values {target_values}")

    # 4. Print a summary of the registered dataset
    print("DATA VALIDATION SUCCESSFUL")
    print("-" * 40)
    print("Dataset path      :", DATA_PATH)
    print("Total records     :", len(df))
    print("Total columns     :", len(df.columns))
    print("Missing values    :", int(df.isnull().sum().sum()))
    print("Duplicate records :", int(df.duplicated().sum()))
    print("\nTarget distribution (ProdTaken):")
    print(df["ProdTaken"].value_counts().to_string())
    print("\nColumn data types:")
    print(df.dtypes.to_string())


if __name__ == "__main__":
    main()
