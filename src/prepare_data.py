"""Data preparation: clean the dataset and create the train / test splits.

Loads the dataset directly from the repository data folder, removes the
unnecessary columns, and saves train.csv and test.csv in artifacts/.
The GitHub Actions workflow uploads that folder as a workflow artifact
so the model building job can use it.
Run from the repository root:  python src/prepare_data.py
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("data", "tourism.csv")
ARTIFACT_DIR = "artifacts"
TARGET = "ProdTaken"

# Index / identifier columns carry no information, and the interaction
# columns are only known after the customer has been contacted, so they
# cannot be used to predict a purchase *before* contacting the customer.
COLUMNS_TO_DROP = [
    "Unnamed: 0",
    "CustomerID",
    "TypeofContact",
    "DurationOfPitch",
    "NumberOfFollowups",
    "ProductPitched",
    "PitchSatisfactionScore",
]


def main():
    df = pd.read_csv(DATA_PATH)
    print("Loaded dataset:", df.shape)

    # Remove exact duplicate records (the index column is ignored for the
    # comparison) and records without a target value
    before = len(df)
    record_columns = [c for c in df.columns if c != "Unnamed: 0"]
    df = df.drop_duplicates(subset=record_columns).dropna(subset=[TARGET])
    print("Rows removed during cleaning:", before - len(df))

    # Remove unnecessary columns
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")

    # Clean text columns: trim spaces and fix the 'Fe Male' spelling of Female
    text_columns = [c for c in df.columns
                    if not pd.api.types.is_numeric_dtype(df[c])]
    for column in text_columns:
        df[column] = df[column].str.strip()
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # Stratified split keeps the same share of buyers in train and test
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df[TARGET]
    )

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(ARTIFACT_DIR, "train.csv"), index=False)
    test_df.to_csv(os.path.join(ARTIFACT_DIR, "test.csv"), index=False)

    print("DATA PREPARATION COMPLETED")
    print("-" * 40)
    print("Columns kept   :", df.columns.tolist())
    print("Training shape :", train_df.shape)
    print("Testing shape  :", test_df.shape)
    print("Buyer share    : train %.3f | test %.3f"
          % (train_df[TARGET].mean(), test_df[TARGET].mean()))


if __name__ == "__main__":
    main()
