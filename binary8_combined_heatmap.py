import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load the data
input_file = "merged_project_data.xlsx"
df = pd.read_excel(input_file)
print(f"Loaded {len(df)} participants from {input_file}")

# Social tests
social_tests = [
    "Sociometric",
    "Personal Interview",
    "Lecture",
    "Tent Building",
    "ObjectBuilding",
    "Water Station",
    "Group Discussion",
]

# Professional tests
professional_tests = [
    "Technical Interview",
    "Lower-body Rappelling & Locking",
    "Prusik Climbing & Knot Passing",
    "Knot Passing while Rappelling (lower harness)",
    "Knot Passing while Rappelling (upper harness)",
]

# Social targets
social_targets = [
    "Social Grade – Course",
    "Social Grade – Regular Service",
    "Total Votes",
    "Training Commander",
    "Overall Average Soc",
]

# Professional targets
professional_targets = [
    "Professional Grade – Course",
    "Professional Grade – Regular Service",
    "Total Votes",
    "Training Commander",
    "Professional Level Soc",
]

# Combined lists
tests = social_tests + professional_tests
targets = social_targets + professional_targets

# Find available columns
available_tests = [col for col in tests if col in df.columns]
available_targets = [col for col in targets if col in df.columns]

missing_tests = [col for col in tests if col not in df.columns]
missing_targets = [col for col in targets if col not in df.columns]

if missing_tests:
    print(f"Missing test columns: {missing_tests}")
if missing_targets:
    print(f"Missing target columns: {missing_targets}")

if not available_tests or not available_targets:
    raise ValueError("Not enough matching columns to calculate correlations.")

# Special handling for Training Commander: treat null as 0
if "Training Commander" in df.columns:
    df["Training Commander"] = df["Training Commander"].fillna(0)
    print("Note: Training Commander null values treated as 0")

# Binary encoding
# Tests: 8 -> 1, else 0; Targets stay original values
# Keep NaN where original value is NaN
binary_df = df.copy()

for test in available_tests:
    binary_df[test] = (binary_df[test] == 8).astype(int)

# Build correlation matrix
corr_matrix = pd.DataFrame(index=available_tests, columns=available_targets, dtype=float)

for test in available_tests:
    for target in available_targets:
        pair = binary_df[[test, target]].dropna()
        if len(pair) > 1:
            if pair[test].nunique() >= 2 and pair[target].nunique() >= 2:
                corr_matrix.loc[test, target] = pair[test].corr(pair[target])

# Save matrix to CSV
matrix_csv = "combined_binary8_correlation_matrix.csv"
corr_matrix.to_csv(matrix_csv)
print(f"Saved correlation matrix: {matrix_csv}")

# Save long-form CSV with NaN correlations removed
list_csv = "combined_binary8_correlation_list.csv"
(
    corr_matrix
    .stack(dropna=True)
    .reset_index()
    .rename(columns={"level_0": "Test", "level_1": "Target", 0: "Correlation"})
    .to_csv(list_csv, index=False)
)
print(f"Saved correlation list (NaN removed): {list_csv}")

# Readable 2D heatmap
plt.figure(figsize=(18, 9))
sns.heatmap(
    corr_matrix,
    cmap="vlag",
    center=0,
    linewidths=0.4,
    linecolor="#f0f0f0",
    cbar_kws={"label": "Correlation"},
)
plt.title("Binary Test=8 vs Targets (Correlation)")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

heatmap_png = "combined_binary8_correlation_heatmap.png"
plt.savefig(heatmap_png, dpi=200)
print(f"Saved heatmap: {heatmap_png}")
