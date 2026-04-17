"""
Compute and visualize correlation heat maps for specified officer and social metric groups.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_FILE = Path("merged_project_data.xlsx")
HEATMAP_DIR = Path("heat_map")

RENAME_MAP = {
    "Professional Grade � Course": "Professional Grade – Course",
    "Professional Grade � Regular Service": "Professional Grade – Regular Service",
    "Social Grade � Course": "Social Grade – Course",
    "Social Grade � Regular Service": "Social Grade – Regular Service",
}

FEATURE_SETS = [
    {
        "name": "officer",
        "title": "Requested officer feature correlations",
        "output": HEATMAP_DIR / "requested_features_heatmap.png",
        "features": [
            "Total Votes",
            "Professional Level Soc",
            "Command Fit Votes Soc",
            "Professional Grade – Course",
            "Professional Grade – Regular Service",
        ],
        "labels": {
            "Total Votes": "Total Votes",
            "Professional Level Soc": "Prof Level",
            "Command Fit Votes Soc": "Command Fit",
            "Professional Grade – Course": "Prof Grade – Course",
            "Professional Grade – Regular Service": "Prof Grade – Reg Service",
        },
    },
    {
        "name": "social",
        "title": "Social metrics + votes correlations",
        "output": HEATMAP_DIR / "social_metrics_heatmap.png",
        "features": [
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
        "labels": {
            "Overall Average Soc": "Avg Soc",
            "Overall Percentile Soc": "Pctile Soc",
            "Professional Level Soc": "Prof Level",
            "Teamwork Soc": "Teamwork",
            "Responsibility Soc": "Responsib.",
            "Reliability Soc": "Reliability",
            "Interpersonal Skills Soc": "Interpersonal",
            "Motivation Soc": "Motivation",
            "Total Votes": "Total Votes",
            "Social Grade – Course": "Social Grade – Course",
            "Social Grade – Regular Service": "Social Grade – Reg Service",
            "Command Fit Votes Soc": "Command Fit",
        },
    },
]

SOC_STATIONS = [
    "Sociometric",
    "Personal Interview",
    "Lecture",
    "Tent Building",
    "ObjectBuilding",
    "Water Station",
    "Group Discussion",
    "Technical Interview",
    "Lower-body Rappelling & Locking",
    "Prusik Climbing & Knot Passing",
    "Knot Passing while Rappelling (lower harness)",
    "Knot Passing while Rappelling (upper harness)",
]

SOC_TARGETS = [
    "Overall Average Soc",
    "Social Grade – Course",
    "Social Grade – Regular Service",
]

SOC_LABELS = {
    "Sociometric": "Overall Sociometric",
    "Personal Interview": "Personal Interview",
    "Lecture": "Lecture",
    "Tent Building": "Tent Building",
    "ObjectBuilding": "Object Building",
    "Water Station": "Water Station",
    "Group Discussion": "Group Discussion",
    "Technical Interview": "Technical Interview",
    "Lower-body Rappelling & Locking": "Lower-body Rappel",
    "Prusik Climbing & Knot Passing": "Prusik Climb",
    "Knot Passing while Rappelling (lower harness)": "Knot Pass (Lower)",
    "Knot Passing while Rappelling (upper harness)": "Knot Pass (Upper)",
    "Overall Average Soc": "Overall Avg Soc",
    "Social Grade – Course": "Social Grade – Course",
    "Social Grade – Regular Service": "Social Grade – Reg Service",
}

SOC_TARGET_TABLE = HEATMAP_DIR / "social_station_target_correlations.csv"
SOC_TARGET_HEATMAP = HEATMAP_DIR / "social_station_target_heatmap.png"
SOC_TARGET_TITLE = "Social station vs target correlations"


def plot_heatmap(
    corr_matrix: pd.DataFrame,
    title: str,
    labels: dict[str, str],
    output_path: Path,
    square: bool = True,
) -> None:
    display_corr = corr_matrix.rename(index=labels, columns=labels)
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        display_corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        cbar_kws={"shrink": 0.75},
        annot_kws={"fontsize": 9},
        square=square,
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved heat map to {output_path}")


def main() -> None:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns=RENAME_MAP)

    for set_config in FEATURE_SETS:
        subset = df[set_config["features"]].apply(pd.to_numeric, errors="coerce")
        corr_matrix = subset.corr()
        plot_heatmap(corr_matrix, set_config["title"], set_config["labels"], set_config["output"])

    soc_columns = SOC_STATIONS + SOC_TARGETS
    soc_subset = df[soc_columns].apply(pd.to_numeric, errors="coerce")
    soc_corr = soc_subset.corr().loc[SOC_STATIONS, SOC_TARGETS]
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    soc_corr.to_csv(SOC_TARGET_TABLE, float_format="%.4f")
    plot_heatmap(soc_corr, SOC_TARGET_TITLE, SOC_LABELS, SOC_TARGET_HEATMAP, square=False)
    print(f"Saved station vs target correlation table to {SOC_TARGET_TABLE}")


if __name__ == "__main__":
    main()
