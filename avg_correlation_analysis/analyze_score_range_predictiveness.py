import pandas as pd
import numpy as np
import os

# Load the data
file_path = r'c:\Users\yoyo7\PycharmProjects\Data_Project\merged_project_data.xlsx'
df = pd.read_excel(file_path)

# Individual feature/station columns
stations = [
    'Sociometric',
    'Personal Interview',
    'Tent Building',
    'ObjectBuilding',
    'Water Station',
    'Group Discussion'
]

# Target columns - use key ones
target_columns = [
    'Overall Average Soc',
    'Professional Level Soc',
    'Reliability Soc',
    'Job Fit Soc',
    'Total Votes',
]

print("="*140)
print("SCORE RANGE PREDICTIVENESS ANALYSIS")
print("="*140)
print("\nAnalyzing: Which score RANGES (low vs high) are most predictive of positive outcomes?")
print("Method: For each station, bin scores and show average target values for each bin\n")

# For each target, compare low vs high scores
summary_results = []

for station in stations:
    print(f"\n{'='*140}")
    print(f"STATION: {station}")
    print('='*140)
    
    # Create score bins for this station
    # Remove NaN values, treat them as 0
    station_scores = df[station].fillna(0)
    
    # Define bins: Low (0-2), Medium-Low (2-3), Medium (3-4), Medium-High (4-5), High (5+)
    bins = [0, 2, 3, 4, 5, 10]
    labels = ['Low (0-2)', 'Med-Low (2-3)', 'Medium (3-4)', 'Med-High (4-5)', 'High (5+)']
    
    df['Score_Bin'] = pd.cut(station_scores, bins=bins, labels=labels, right=False)
    
    print(f"\nScore Distribution:")
    print(df['Score_Bin'].value_counts().sort_index())
    
    print(f"\n{'Bin':<18} {'Count':<8} {' | '.join([f'{t:<18}' for t in target_columns])}")
    print("-" * 140)
    
    for bin_label in labels:
        bin_data = df[df['Score_Bin'] == bin_label]
        count = len(bin_data)
        
        if count > 0:
            means = []
            for target in target_columns:
                mean_val = bin_data[target].fillna(0).mean()
                means.append(f"{mean_val:<18.3f}")
            
            print(f"{bin_label:<18} {count:<8} {' | '.join(means)}")
            
            # Store for comparison
            for target in target_columns:
                mean_val = bin_data[target].fillna(0).mean()
                summary_results.append({
                    'Station': station,
                    'Score_Bin': bin_label,
                    'Target': target,
                    'Mean_Target_Value': mean_val,
                    'Sample_Size': count
                })
    
    # Calculate correlation between score and each target
    print(f"\nScore Range Analysis - Which range has highest target values?")
    for target in target_columns:
        valid_mask = ~(station_scores.isna() | df[target].isna())
        valid_scores = station_scores[valid_mask]
        valid_targets = df[valid_mask][target]
        
        # Find if low or high scores correlate with high target values
        low_scorers = df[station_scores <= 2][target].fillna(0)
        high_scorers = df[station_scores >= 5][target].fillna(0)
        
        if len(low_scorers) > 0 and len(high_scorers) > 0:
            diff = high_scorers.mean() - low_scorers.mean()
            direction = "HIGH scores better" if diff > 0 else "LOW scores better"
            print(f"  {target:<35}: Low(0-2)={low_scorers.mean():.3f}, High(5+)={high_scorers.mean():.3f} -> {direction} (diff: {diff:.3f})")

# Create summary dataframe
summary_df = pd.DataFrame(summary_results)

# Save detailed results
output_folder = r'c:\Users\yoyo7\PycharmProjects\Data_Project\avg_correlation_analysis'
summary_csv = os.path.join(output_folder, 'score_range_predictiveness_detailed.csv')
summary_df.to_csv(summary_csv, index=False)

# Create pivot table for easier viewing
print("\n" + "="*140)
print("SUMMARY: LOW SCORES (0-2) vs HIGH SCORES (5+)")
print("="*140)

pivot_data = []
for station in stations:
    for target in target_columns:
        # Low scores
        low_data = df[(df[station].fillna(0) <= 2)][target].fillna(0)
        low_mean = low_data.mean()
        low_n = len(low_data)
        
        # High scores
        high_data = df[(df[station].fillna(0) >= 5)][target].fillna(0)
        high_mean = high_data.mean()
        high_n = len(high_data)
        
        # Difference and direction
        diff = high_mean - low_mean
        better = "HIGH" if diff > 0 else "LOW"
        
        pivot_data.append({
            'Station': station,
            'Target': target,
            'Low_Score_Mean': low_mean,
            'Low_Score_N': low_n,
            'High_Score_Mean': high_mean,
            'High_Score_N': high_n,
            'Difference': diff,
            'Better_Range': better
        })

pivot_df = pd.DataFrame(pivot_data)

# Display readable summary
print(f"\n{'Station':<20} {'Target':<25} {'Low(0-2) Mean':<15} {'High(5+) Mean':<15} {'Diff':<10} {'Better':<10}")
print("-" * 140)
for _, row in pivot_df.iterrows():
    print(f"{row['Station']:<20} {row['Target']:<25} {row['Low_Score_Mean']:<15.3f} {row['High_Score_Mean']:<15.3f} {row['Difference']:<10.3f} {row['Better_Range']:<10}")

# Save pivot
pivot_csv = os.path.join(output_folder, 'low_vs_high_score_comparison.csv')
pivot_df.to_csv(pivot_csv, index=False)

print(f"\n\nDetailed analysis saved to:")
print(f"  - {summary_csv}")
print(f"  - {pivot_csv}")

# Final insight
print("\n" + "="*140)
print("INTERPRETATION GUIDE")
print("="*140)
print("""
If HIGH scores (5+) have HIGHER means on targets → HIGH scores are predictive (better outcomes)
If LOW scores (0-2) have HIGHER means on targets → LOW scores are paradoxically better (inverse relationship)
If DIFFERENCE is small → Score range doesn't matter much for that target

For each Station-Target combination, check the 'Better_Range' column to see which score level
is associated with better outcomes.
""")
