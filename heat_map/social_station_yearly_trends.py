"""Analyze social station correlations per team (year) to detect improvement trends."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_FILE = Path("merged_project_data.xlsx")
HEATMAP_DIR = Path("heat_map")
OUTPUT_DIR = HEATMAP_DIR / "station_trends"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RENAME_MAP = {
    "Professional Grade � Course": "Professional Grade – Course",
    "Professional Grade � Regular Service": "Professional Grade – Regular Service",
    "Social Grade � Course": "Social Grade – Course",
    "Social Grade � Regular Service": "Social Grade – Regular Service",
}

SOC_STATIONS: list[str] = [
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

SOC_TARGETS: list[str] = [
    "Overall Average Soc",
    "Social Grade – Course",
    "Social Grade – Regular Service",
]

TEAM_COLUMN = "Team Number"
STATION_MEAN_LABEL = "All Stations Avg"

YEARLY_CORR_PATH = OUTPUT_DIR / "social_station_yearly_correlations.csv"
YEARLY_CORR_WIDE_PATH = OUTPUT_DIR / "social_station_yearly_correlations_wide.csv"
TREND_SLOPES_PATH = OUTPUT_DIR / "social_station_yearly_trend_slopes.csv"
TREND_PLOT_TEMPLATE = OUTPUT_DIR / "social_station_trend_{target}.png"
AVG_PLOT_TEMPLATE = OUTPUT_DIR / "social_station_avg_trend_{target}.png"


def load_dataset() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE)
    return df.rename(columns=RENAME_MAP)


def prepare_numeric(df: pd.DataFrame) -> pd.DataFrame:
    needed_cols = [TEAM_COLUMN] + SOC_STATIONS + SOC_TARGETS
    numeric = df[needed_cols].copy()
    numeric[TEAM_COLUMN] = pd.to_numeric(numeric[TEAM_COLUMN], errors="coerce")
    numeric[SOC_STATIONS + SOC_TARGETS] = numeric[SOC_STATIONS + SOC_TARGETS].apply(
        pd.to_numeric, errors="coerce"
    )
    numeric[STATION_MEAN_LABEL] = numeric[SOC_STATIONS].mean(axis=1)
    return numeric.dropna(subset=[TEAM_COLUMN])


def compute_yearly_correlations(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float]] = []
    for team_value, team_df in df.groupby(TEAM_COLUMN):
        if len(team_df) < 3:
            continue
        corr_matrix = team_df[SOC_STATIONS + SOC_TARGETS].corr().loc[SOC_STATIONS, SOC_TARGETS]
        for station in SOC_STATIONS:
            for target in SOC_TARGETS:
                records.append(
                    {
                        TEAM_COLUMN: team_value,
                        "Station": station,
                        "Target": target,
                        "Correlation": corr_matrix.at[station, target],
                    }
                )
        avg_corr = team_df[[STATION_MEAN_LABEL] + SOC_TARGETS].corr().loc[
            STATION_MEAN_LABEL, SOC_TARGETS
        ]
        for target in SOC_TARGETS:
            records.append(
                {
                    TEAM_COLUMN: team_value,
                    "Station": STATION_MEAN_LABEL,
                    "Target": target,
                    "Correlation": avg_corr.at[target],
                }
            )
    return pd.DataFrame.from_records(records)


def save_correlation_tables(corr_df: pd.DataFrame) -> None:
    corr_df.sort_values(["Station", "Target", TEAM_COLUMN]).to_csv(
        YEARLY_CORR_PATH, index=False, float_format="%.4f"
    )
    wide = corr_df.pivot_table(
        values="Correlation",
        index=["Station", "Target"],
        columns=TEAM_COLUMN,
    )
    wide.sort_index().to_csv(YEARLY_CORR_WIDE_PATH, float_format="%.4f")


def compute_trend_slopes(corr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (station, target), group in corr_df.groupby(["Station", "Target"]):
        valid = group.dropna(subset=["Correlation"])
        if len(valid[TEAM_COLUMN].unique()) < 2:
            continue
        sorted_group = valid.sort_values(TEAM_COLUMN)
        slope = np.polyfit(sorted_group[TEAM_COLUMN], sorted_group["Correlation"], 1)[0]
        rows.append({"Station": station, "Target": target, "TrendSlope": slope})
    trend_df = pd.DataFrame(rows).sort_values(["Target", "Station"])
    trend_df.to_csv(TREND_SLOPES_PATH, index=False, float_format="%.6f")
    return trend_df


def _station_order() -> Iterable[str]:
    # Keep stations grouped while ensuring the aggregate line is drawn last for readability.
    return [station for station in SOC_STATIONS] + [STATION_MEAN_LABEL]


def plot_station_trends(corr_df: pd.DataFrame) -> None:
    ordered_station = pd.CategoricalDtype(categories=_station_order(), ordered=True)
    corr_df = corr_df.copy()
    corr_df["Station"] = corr_df["Station"].astype(ordered_station)
    for target in SOC_TARGETS:
        subset = corr_df[corr_df["Target"] == target].dropna(subset=["Correlation"])
        if subset.empty:
            continue
        plt.figure(figsize=(10, 6))
        sns.lineplot(
            data=subset,
            x=TEAM_COLUMN,
            y="Correlation",
            hue="Station",
            marker="o",
            palette="tab20",
        )
        plt.title(f"Station correlations vs {target} by team")
        plt.ylim(-1, 1)
        plt.ylabel("Pearson correlation")
        plt.tight_layout()
        output_path = TREND_PLOT_TEMPLATE.with_name(
            TREND_PLOT_TEMPLATE.name.format(target=target.replace(" ", "_").lower())
        )
        plt.savefig(output_path, dpi=300)
        plt.close()

        avg_subset = subset[subset["Station"] == STATION_MEAN_LABEL]
        if avg_subset.empty:
            continue
        plt.figure(figsize=(6, 4))
        sns.lineplot(
            data=avg_subset,
            x=TEAM_COLUMN,
            y="Correlation",
            marker="o",
            color="tab:red",
        )
        plt.title(f"Average station correlation vs {target}")
        plt.ylim(-1, 1)
        plt.ylabel("Pearson correlation")
        plt.tight_layout()
        avg_path = AVG_PLOT_TEMPLATE.with_name(
            AVG_PLOT_TEMPLATE.name.format(target=target.replace(" ", "_").lower())
        )
        plt.savefig(avg_path, dpi=300)
        plt.close()


def main() -> None:
    df = load_dataset()
    numeric = prepare_numeric(df)
    corr_df = compute_yearly_correlations(numeric)
    if corr_df.empty:
        print("No yearly correlations computed; check data availability.")
        return
    save_correlation_tables(corr_df)
    trend_df = compute_trend_slopes(corr_df)
    plot_station_trends(corr_df)
    print(f"Saved yearly correlation table to {YEARLY_CORR_PATH}")
    print(f"Saved wide correlation table to {YEARLY_CORR_WIDE_PATH}")
    print(f"Saved trend slopes to {TREND_SLOPES_PATH}")
    if not trend_df.empty:
        top_risers = trend_df.sort_values("TrendSlope", ascending=False).head(5)
        print("Top improving station-target pairs:")
        print(top_risers.to_string(index=False))


if __name__ == "__main__":
    main()
