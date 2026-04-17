import pandas as pd
import numpy as np

# Load the data
df = pd.read_excel('merged_project_data.xlsx')

# Use all participants
df = df.copy()
print(f"Loaded {len(df)} participants")

# Define the test columns
tests = [
    'Sociometric',
    'Personal Interview',
    'Lecture',
    'Tent Building',
    'ObjectBuilding',
    'Water Station',
    'Group Discussion'
]

# Define the target columns
targets = [
    'Social Grade – Course',
    'Social Grade – Regular Service',
    'Total Votes',
    'Training Commander',
    'Overall Average Soc'
]

# Check which columns exist in the dataframe
print("Checking for columns in the dataset...")
print("\nAvailable columns:")
print(df.columns.tolist())

# Find exact matches or close matches
available_tests = []
available_targets = []

for test in tests:
    if test in df.columns:
        available_tests.append(test)
    else:
        # Try to find close matches
        close_matches = [col for col in df.columns if test.lower() in col.lower()]
        if close_matches:
            print(f"\nNote: '{test}' not found, but found similar: {close_matches}")
        else:
            print(f"\nWarning: '{test}' not found in dataset")

for target in targets:
    if target in df.columns:
        available_targets.append(target)
    else:
        # Try to find close matches
        close_matches = [col for col in df.columns if target.lower() in col.lower()]
        if close_matches:
            print(f"\nNote: '{target}' not found, but found similar: {close_matches}")
        else:
            print(f"\nWarning: '{target}' not found in dataset")

print(f"\n\nFound {len(available_tests)} test columns: {available_tests}")
print(f"Found {len(available_targets)} target columns: {available_targets}")

# Special handling for Training Commander: treat null as 0
if 'Training Commander' in df.columns:
    df['Training Commander'] = df['Training Commander'].fillna(0)
    print("\nNote: Training Commander null values treated as 0")

# Calculate correlations if we have both tests and targets
if available_tests and available_targets:
    # Binary encoding: tests==8 -> 1, else 0; targets>=8 -> 1, else 0
    df_bin = df.copy()
    for test in available_tests:
        df_bin[test] = (df_bin[test] == 8).astype(int)
    for target in available_targets:
        df_bin[target] = (df_bin[target] >= 8).astype(int)

    # Create a correlation matrix
    correlation_results = []

    for test in available_tests:
        for target in available_targets:
            # Find common indices (rows with both values present)
            common_idx = df_bin[[test, target]].dropna().index

            if len(common_idx) > 1:
                correlation = df_bin.loc[common_idx, test].corr(df_bin.loc[common_idx, target])
                n_samples = len(common_idx)

                correlation_results.append({
                    'Test': test,
                    'Target': target,
                    'Correlation': correlation,
                    'N_Samples': n_samples
                })

    # Create DataFrame from results
    results_df = pd.DataFrame(correlation_results)

    # Also create a pivot table for easier viewing
    pivot_df = results_df.pivot(index='Test', columns='Target', values='Correlation')

    # Add average column to the matrix
    pivot_df['Average'] = pivot_df.mean(axis=1)

    # Add average row to the matrix
    pivot_df.loc['Average'] = pivot_df.mean(axis=0)

    # Save to CSV
    results_df.to_csv('social_test_target_correlations_binary8.csv', index=False)
    pivot_df.to_csv('social_test_target_correlations_matrix_binary8.csv')

    print("\n\nBinary Correlation Results (All Participants):")
    print("=" * 80)
    print(results_df.to_string(index=False))

    print("\n\nBinary Correlation Matrix (All Participants):")
    print("=" * 80)
    print(pivot_df.to_string())

    print("\n\nFiles saved:")
    print("- social_test_target_correlations_binary8.csv (detailed results)")
    print("- social_test_target_correlations_matrix_binary8.csv (matrix format)")
else:
    print("\n\nERROR: Could not find enough matching columns to calculate correlations.")
    print("Please check the column names in the Excel file.")
