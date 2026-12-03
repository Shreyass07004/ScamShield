from pathlib import Path

import numpy as np
import pandas as pd


# Resolve paths from this script so it works regardless of the launch directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "fake_job_postings.csv"

# Use the existing project-root CSV if the requested dataset folder is absent.
if not DATASET_PATH.is_file():
    DATASET_PATH = PROJECT_DIR / "fake_job_postings.csv"

if not DATASET_PATH.is_file():
    raise FileNotFoundError(
        "Could not find fake_job_postings.csv in the dataset folder "
        "or the project root."
    )

# Load the CSV without changing the original dataset.
data = pd.read_csv(DATASET_PATH)

print(f"Dataset loaded from: {DATASET_PATH}")

print("\nFirst 5 records:")
print(data.head())

print("\nNumber of rows and columns:")
print(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")

print("\nColumn names:")
print(data.columns.tolist())

print("\nMissing values in each column:")
print(data.isnull().sum())

print("\nFraudulent column distribution:")
if "fraudulent" not in data.columns:
    raise KeyError("The dataset does not contain a 'fraudulent' column.")
print(data["fraudulent"].value_counts(dropna=False))

print("\nDuplicate records:")
print(f"Number of duplicate rows: {data.duplicated().sum()}")
