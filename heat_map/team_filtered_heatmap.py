"""Generate a correlation heat map limited to teams 10–13.

Uses the same preprocessing as the full-population correlation analysis but
filters the data to the requested team numbers before computing correlations.
"""
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DATA_FILE = Path("merged_project_data.xlsx")
BASE_CORR_FILE = Path("feature_correlations.csv")
OUTPUT_DIR = Path("heat_map")
TEAM_NUMBERS = {10, 11, 12, 13}

# Map mojibake columns to the expected names
RENAME_MAP = {
    "Professional Grade � Course": "Professional Grade – Course",
    "Professional Grade � Regular Service": "Professional Grade – Regular Service",
    "Social Grade � Course": "Social Grade – Course",
    "Social Grade � Regular Service": "Social Grade – Regular Service",
}

# Non-feature columns that should not be part of the correlation matrix
EXCLUDE_COLS = {
    "Name",
    "Gender",
    "Team Name",
    "Team Number",
    "Instructor 1",
    "Instructor 2",
    "Instructor 3",
    "Questionnaire Trainee Number Soc",
    "Selected Trainee Number\xa01 Soc",
    "Selected Trainee Number\xa02 Soc",
    "Selected Trainee Number\xa03 Soc",
}

ROLE_COLUMNS = [
    "Training Commander",
    "Officer",
    "Course Sergeant",
    "Course Commander",
    "Head of Department",
    "Equipment Manager",
    "Medic",
]


def save_with_fallback(df: pd.DataFrame, path: Path) -> Path:
    """Save a DataFrame to CSV, falling back if the target is locked."""
    try:
        df.to_csv(path)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_unlocked{path.suffix}")
        df.to_csv(alt)
        print(f"Warning: could not write {path}; saved to {alt} instead")
        return alt


def normalize_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing role flags with zero."""
    for col in ROLE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Apply renaming, filtering, and numeric selection prior to correlation."""
    df = df.rename(columns=RENAME_MAP)
    df = normalize_roles(df)

    if "Total Drop" in df.columns:
        df["Total Drop"] = df["Total Drop"].astype(bool).astype(int)

    filtered = df[df.get("Team Number").isin(TEAM_NUMBERS)].copy()
    if filtered.empty:
        raise ValueError("No rows found for team numbers 10–13")

    numeric_df = filtered.select_dtypes(include=[np.number])
    numeric_df = numeric_df.drop(columns=[col for col in EXCLUDE_COLS if col in numeric_df.columns], errors="ignore")

    # Drop columns with zero variance; they do not contribute to correlations
    nunique = numeric_df.nunique()
    keep_cols = nunique[nunique > 1].index
    numeric_df = numeric_df[keep_cols]

    return numeric_df


def compute_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation matrix for the given frame."""
    return df.corr(method="pearson")


def plot_heatmap(corr: pd.DataFrame, output_path: Path, title: str) -> None:
    """Render a seaborn heat map for the correlation matrix."""
    plt.figure(figsize=(18, 14))
    sns.heatmap(
        corr,
        cmap="vlag",
        vmin=-1,
        vmax=1,
        center=0,
        annot=False,
        square=True,
        cbar_kws={"shrink": 0.75},
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.title(title)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        plt.savefig(output_path, dpi=300)
    except PermissionError:
        alt = output_path.with_name(f"{output_path.stem}_unlocked{output_path.suffix}")
        plt.savefig(alt, dpi=300)
        print(f"Warning: could not write {output_path}; saved to {alt} instead")
    plt.close()


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found")

    df = pd.read_excel(DATA_FILE)
    numeric_df = preprocess(df)
    corr_matrix = compute_correlation(numeric_df)

    csv_path = OUTPUT_DIR / "feature_correlations_teams_10_13.csv"
    png_path = OUTPUT_DIR / "feature_correlations_teams_10_13.png"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = save_with_fallback(corr_matrix, csv_path)
    plot_heatmap(corr_matrix, png_path, "Feature Correlations (Teams 10–13)")

    print(f"Saved correlation matrix: {csv_path}")
    print(f"Saved heat map: {png_path}")

    if not BASE_CORR_FILE.exists():
        print(f"Base correlation file {BASE_CORR_FILE} not found; skipping difference heat map")
        return

    base_corr = pd.read_csv(BASE_CORR_FILE, index_col=0)
    common = corr_matrix.index.intersection(base_corr.index)
    if common.empty:
        print("No overlapping features between filtered and base correlations; skipping difference heat map")
        return

    corr_aligned = corr_matrix.loc[common, common]
    base_aligned = base_corr.loc[common, common]
    diff = corr_aligned - base_aligned

    diff_csv = OUTPUT_DIR / "feature_correlations_diff_teams_10_13.csv"
    diff_png = OUTPUT_DIR / "feature_correlations_diff_teams_10_13.png"

    diff_csv = save_with_fallback(diff, diff_csv)
    plot_heatmap(diff, diff_png, "Correlation Difference (Teams 10–13 minus All)")

    print(f"Saved difference matrix: {diff_csv}")
    print(f"Saved difference heat map: {diff_png}")


if __name__ == "__main__":
    main()
