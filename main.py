"""Experiment 2: Titanic data inspection, cleaning and analysis with Pandas/NumPy."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE_CSV = ROOT / "titanic.csv"
CLEAN_CSV = ROOT / "titanic_cleaned.csv"
SOURCE_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def heading(label):
    print("\n" + "=" * 62)
    print(label)
    print("=" * 62)


def load_table():
    """Use the cached dataset, or download it on the first run."""
    if SOURCE_CSV.exists():
        print("Reading the local Titanic dataset.")
        return pd.read_csv(SOURCE_CSV)
    print("Downloading the Titanic dataset...")
    table = pd.read_csv(SOURCE_URL)
    table.to_csv(SOURCE_CSV, index=False)
    return table


def inspect_table(table):
    heading("1. DATA INSPECTION")
    print("Rows and columns:", table.shape)
    print("\nPreview:")
    print(table.head())
    print("\nColumn types and non-null counts:")
    table.info()
    print("\nDescriptive statistics:")
    print(table.describe())
    print("\nMissing entries:")
    print(table.isna().sum())
    print("\nDuplicate records:", table.duplicated().sum())


def clean_table(table):
    heading("2. DATA CLEANING")
    result = table.copy()

    result["Age"] = result["Age"].fillna(result["Age"].median())
    common_port = result["Embarked"].mode()
    if not common_port.empty:
        result["Embarked"] = result["Embarked"].fillna(common_port.iloc[0])
    result["Cabin"] = result["Cabin"].fillna("Unknown")

    print("Missing cells after filling selected columns:", int(result.isna().sum().sum()))
    initial_rows = len(result)
    result = result.drop_duplicates().copy()
    print("Duplicate rows discarded:", initial_rows - len(result))

    result["Survived"] = result["Survived"].astype(bool)
    for field in ("Pclass", "Sex", "Embarked"):
        result[field] = result[field].astype("category")
    result["Age"] = result["Age"].round().astype(int)

    print("\nTypes after conversion:")
    print(result.dtypes)
    return result


def analyse_passengers(table):
    heading("3. FILTERING AND ORDERING")
    women_in_first = table[(table["Sex"] == "female") & (table["Pclass"] == 1)]
    print("Female passengers in first class:", len(women_in_first))

    young_survivors = table[(table["Age"] < 12) & table["Survived"]]
    print("\nSurvivors younger than 12:")
    print(young_survivors[["Name", "Age", "Pclass"]].head())

    print("\nFive highest fares:")
    print(table.nlargest(5, "Fare")[["Name", "Pclass", "Fare"]])
    print("\nFive greatest ages:")
    print(table.nlargest(5, "Age")[["Name", "Age"]])

    heading("4. GROUPING AND SUMMARY")
    print("Survival fraction by sex:")
    print(table.groupby("Sex", observed=True)["Survived"].mean().round(3))
    print("\nSurvival fraction by class:")
    print(table.groupby("Pclass", observed=True)["Survived"].mean().round(3))

    class_report = table.groupby("Pclass", observed=True).agg(
        passenger_total=("PassengerId", "count"),
        mean_age=("Age", "mean"),
        mean_fare=("Fare", "mean"),
        highest_fare=("Fare", "max"),
    ).round(2)
    print("\nPassenger class summary:")
    print(class_report)

    print("\nSurvival fraction by sex and class:")
    print(table.pivot_table(
        values="Survived",
        index="Sex",
        columns="Pclass",
        aggfunc="mean",
        observed=True,
    ).round(3))


def compare_implementations(table):
    heading("5. PYTHON LOOP COMPARED WITH NUMPY")
    fares = np.tile(table["Fare"].to_numpy(), 1000)
    print("Number of fare values:", fares.size)

    start = perf_counter()
    loop_values = [value * 1.10 for value in fares]
    loop_seconds = perf_counter() - start

    start = perf_counter()
    numpy_values = fares * 1.10
    numpy_seconds = perf_counter() - start

    print(f"Loop execution: {loop_seconds:.6f} seconds")
    print(f"NumPy execution: {numpy_seconds:.6f} seconds")
    if numpy_seconds:
        print(f"Measured speed ratio: {loop_seconds / numpy_seconds:.1f}x")
    print("Both approaches give matching values:", np.allclose(loop_values, numpy_values))


def main():
    raw = load_table()
    inspect_table(raw)
    prepared = clean_table(raw)
    analyse_passengers(prepared)
    compare_implementations(prepared)
    prepared.to_csv(CLEAN_CSV, index=False)
    print(f"\nCleaned dataset saved as {CLEAN_CSV.name}")


if __name__ == "__main__":
    main()
