"""Print average pairwise correlations for the requested feature groups."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_FILE = Path("merged_project_data.xlsx")

RENAME_MAP = {
    "Professional Grade � Course": "Professional Grade – Course",
    "Professional Grade � Regular Service": "Professional Grade – Regular Service",
    "Social Grade � Course": "Social Grade – Course",
    "Social Grade � Regular Service": "Social Grade – Regular Service",
}

FEATURE_GROUPS = {
    "officer_prev": [
        "Training Commander",
        "Total Votes",
        "Professional Level Soc",
        "Command Fit Votes Soc",
        "Professional Grade – Course",
        "Professional Grade – Regular Service",
    ],
    "officer_updated": [
        "Total Votes",
        "Professional Level Soc",
        "Command Fit Votes Soc",
        "Professional Grade – Course",
        "Professional Grade – Regular Service",
    ],
    "social_expanded": [
        "Overall Average Soc",
        "Overall Percentile Soc",
        "Professional Level Soc",
        "Teamwork Soc",
        "Responsibility Soc",
        "Reliability Soc",
        "Interpersonal Skills Soc",
        "Motivation Soc",
        "Total Votes",
        "Social Grade – Course",
        "Social Grade – Regular Service",
        "Command Fit Votes Soc",
    ],
}


def avg_offdiag_corr(df: pd.DataFrame) -> float:
    corr = df.corr()
    arr = corr.to_numpy()
    mask = ~np.eye(len(arr), dtype=bool)
    return np.nanmean(arr[mask])


def main() -> None:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns=RENAME_MAP)

    for name, features in FEATURE_GROUPS.items():
        subset = df[features].apply(pd.to_numeric, errors="coerce").dropna()
        if subset.empty or len(subset) < 2:
            print(f"{name}: insufficient complete rows to compute correlations")
            continue
        avg_corr = avg_offdiag_corr(subset)
        print(f"{name}: {avg_corr:.3f}")


if __name__ == "__main__":
    main()
