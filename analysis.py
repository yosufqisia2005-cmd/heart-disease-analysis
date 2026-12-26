"""Educational analysis of the UCI Cleveland Heart Disease dataset.

This project explores historical, de-identified records. It is not a diagnostic tool.
"""
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_FILE = DATA_DIR / "heart.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/quillaja/uci_cleveland_heart_data/"
    "main/heart_cleveland_numeric_categories.csv"
)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def load_dataset() -> pd.DataFrame:
    """Load local CSV; download the public CSV copy if it is not present."""
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_FILE.exists():
        print("Dataset not found. Downloading it from the public source...")
        with urlopen(DATA_URL, timeout=30) as response:
            DATA_FILE.write_bytes(response.read())
    frame = pd.read_csv(DATA_FILE, na_values=["?", "NULL", "null"])
    # The selected CSV already has headers. This check catches wrong files early.
    missing_columns = set(COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_columns)}")
    return frame


def main() -> None:
    print("=" * 68)
    print("UCI HEART DISEASE DATASET - PANDAS AND NUMPY ANALYSIS")
    print("=" * 68)

    # 1. Load and inspect the original data.
    df = load_dataset()
    print("\n1) First five rows:")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nColumn data types:\n", df.dtypes)
    print("\nMissing values per column:\n", df.isna().sum())

    # 2. Clean missing values. ca and thal are coded categorical variables;
    # median imputation could create a code that was not observed, so use mode.
    clean = df.copy()
    for column in ["ca", "thal"]:
        if clean[column].isna().any():
            most_common = clean[column].mode(dropna=True).iloc[0]
            clean[column] = clean[column].fillna(most_common)
            print(f"Filled missing {column} values with mode ({most_common}).")

    # 3. Select rows and columns using both label-based and position-based access.
    print("\n3) loc selection (first five rows, age and cholesterol):")
    print(clean.loc[clean.index[:5], ["age", "chol"]])
    print("\niloc selection (first five rows, first four columns):")
    print(clean.iloc[:5, :4])

    # 4. Filter on two columns. These are exploratory thresholds, not medical cutoffs.
    filtered = clean.loc[(clean["age"] > 50) & (clean["chol"] > 240)]
    print("\n4) Records with age > 50 and cholesterol > 240 (exploratory filter):")
    print(filtered.head())
    print("Filtered rows:", len(filtered))

    # 5. Create a derived column from an existing numeric column.
    clean["age_group"] = (clean["age"] // 10 * 10).astype(int).astype(str) + "s"
    print("\n5) Added age_group column:")
    print(clean[["age", "age_group"]].head())

    # 6. Sort and display the five highest cholesterol readings in this dataset.
    top_five = clean.sort_values("chol", ascending=False).head(5)
    print("\n6) Top five rows by cholesterol:")
    print(top_five[["age", "chol", "target", "age_group"]])

    # 7. Group and calculate at least two statistics.
    grouped = clean.groupby("age_group").agg(
        mean_cholesterol=("chol", "mean"),
        record_count=("age", "count"),
        mean_age=("age", "mean"),
    ).sort_index()
    print("\n7) Grouped statistics by age group:")
    print(grouped.round(2))

    # 8. NumPy analysis on the cholesterol column.
    cholesterol = clean["chol"].to_numpy(dtype=float)
    mean_value = np.mean(cholesterol)
    std_value = np.std(cholesterol)  # NumPy default ddof=0 (population SD).
    max_value = np.max(cholesterol)
    max_position = int(np.argmax(cholesterol))
    print("\n8) NumPy statistics for cholesterol:")
    print(f"Mean: {mean_value:.2f}")
    print(f"Standard deviation (NumPy, ddof=0): {std_value:.2f}")
    print(f"Maximum: {max_value:.2f}")
    print(f"Position of maximum (argmax): {max_position}")

    threshold = mean_value
    above_threshold = np.where(cholesterol > threshold)[0]
    print(f"Number of cholesterol values above the mean ({threshold:.2f}): {len(above_threshold)}")

    # Broadcasting: standardize values using the array mean and standard deviation.
    normalized = (cholesterol - cholesterol.mean()) / cholesterol.std()
    clean["chol_normalized"] = normalized
    print("First five normalized cholesterol values:", np.round(normalized[:5], 3))

    # Pandas Series.std() defaults to ddof=1 (sample SD), while np.std() defaults
    # to ddof=0 (population SD). Therefore the values differ slightly.
    pandas_std = clean["chol"].std()
    numpy_sample_std = np.std(cholesterol, ddof=1)
    print(f"\nPandas sample SD (ddof=1): {pandas_std:.2f}")
    print(f"NumPy sample SD (ddof=1): {numpy_sample_std:.2f}")

    # A small output file makes the cleaned result easy to inspect.
    output_file = DATA_DIR / "heart_cleaned.csv"
    clean.to_csv(output_file, index=False)
    print(f"\nCleaned dataset saved to: {output_file.relative_to(PROJECT_DIR)}")
    print("\nNote: This is an educational exploration of a historical dataset, not medical advice.")


if __name__ == "__main__":
    main()

# Cleaning note: dropna used where missingness is small; fillna for imputed features.
# NumPy note: pandas std uses ddof=1 by default while numpy std uses ddof=0.
