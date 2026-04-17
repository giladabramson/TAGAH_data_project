import pandas as pd
import numpy as np
from scipy import stats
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

# Target columns for correlation
target_columns = [
    'Overall Average Soc',
    'Overall Percentile Soc',
    'Professional Level Soc',
    'Teamwork Soc',
    'Responsibility Soc',
    'Reliability Soc',
    'Interpersonal Skills Soc',
    'Motivation Soc',
    'Job Fit Soc',
    'Command Fit Votes Soc',
    'Total Votes',
    'Training Commander',
    'Social Grade – Regular Service',
    'Social Grade – Course'
]

print("="*120)
print("INDIVIDUAL STATION PREDICTIVENESS ANALYSIS")
print("="*120)

# Store all correlations
all_correlations = {}
station_summary = []

for station in stations:
    print(f"\n{station}")
    print("-" * 120)
    
    correlations = {}
    p_values = {}
    count_significant = 0
    
    for target in target_columns:
        if target in df.columns:
            # Handle NaN as 0
            station_data = df[station].fillna(0)
            target_data = df[target]
            
            # Valid pairs
            valid_mask = ~(station_data.isna() | target_data.isna())
            valid_station = station_data[valid_mask]
            valid_target = target_data[valid_mask]
            
            if len(valid_station) > 1 and valid_station.std() > 0:
                try:
                    corr, p_val = stats.pearsonr(valid_station, valid_target)
                    correlations[target] = corr
                    p_values[target] = p_val
                    
                    if p_val < 0.05:
                        count_significant += 1
                except:
                    correlations[target] = np.nan
                    p_values[target] = np.nan
            else:
                correlations[target] = np.nan
                p_values[target] = np.nan
        else:
            correlations[target] = np.nan
            p_values[target] = np.nan
    
    all_correlations[station] = correlations
    
    # Calculate summary metrics for this station
    valid_corrs = [c for c in correlations.values() if not np.isnan(c)]
    
    if len(valid_corrs) > 0:
        mean_corr = np.mean(valid_corrs)
        max_corr = np.max([abs(c) for c in valid_corrs])
        median_corr = np.median(valid_corrs)
        min_abs_corr = np.min([abs(c) for c in valid_corrs])
    else:
        mean_corr = np.nan
        max_corr = np.nan
        median_corr = np.nan
        min_abs_corr = np.nan
    
    # Print individual target correlations
    print(f"{'Target':<35} {'Correlation':<15} {'P-Value':<15} {'Significant':<12}")
    for target in target_columns:
        if target in correlations:
            corr = correlations[target]
            p_val = p_values[target]
            sig = "Yes*" if (not np.isnan(p_val) and p_val < 0.05) else "No"
            if np.isnan(corr):
                print(f"{target:<35} {'nan':<15} {'nan':<15} {sig:<12}")
            else:
                print(f"{target:<35} {corr:<15.4f} {p_val:<15.6f} {sig:<12}")
    
    # Print summary for this station
    print(f"\nSUMMARY FOR {station}:")
    print(f"  Mean Correlation:          {mean_corr:>8.4f}")
    print(f"  Max Absolute Correlation:  {max_corr:>8.4f}")
    print(f"  Median Correlation:        {median_corr:>8.4f}")
    print(f"  Significant Correlations:  {count_significant:>8} / {len(target_columns)}")
    
    # Add to summary list
    station_summary.append({
        'Station': station,
        'Mean_Correlation': mean_corr,
        'Max_Abs_Correlation': max_corr,
        'Median_Correlation': median_corr,
        'Significant_Count': count_significant,
        'Valid_Correlations': len(valid_corrs)
    })

# Create summary dataframe
summary_df = pd.DataFrame(station_summary)

# Calculate a "Predictiveness Score" - normalized combination of metrics
# Normalize each metric to 0-100 scale, then average
max_mean = summary_df['Mean_Correlation'].max()
max_max = summary_df['Max_Abs_Correlation'].max()
max_sig = summary_df['Significant_Count'].max()

summary_df['Predictiveness_Score'] = (
    (summary_df['Mean_Correlation'] / max_mean * 40) +  # 40% weight on mean
    (summary_df['Max_Abs_Correlation'] / max_max * 30) +  # 30% weight on max
    (summary_df['Significant_Count'] / max_sig * 30)      # 30% weight on significant count
)

summary_df['Predictiveness_Score_Rounded'] = summary_df['Predictiveness_Score'].round(0).astype(int)

# Sort by predictiveness score
summary_df = summary_df.sort_values('Predictiveness_Score', ascending=False)

print("\n" + "="*120)
print("OVERALL STATION PREDICTIVENESS RANKING")
print("="*120)
print(f"{'Rank':<6} {'Station':<25} {'Mean Corr':<12} {'Max |Corr|':<12} {'Sig. Count':<12} {'Predictiveness Score':<20}")
print("-"*120)
for idx, (_, row) in enumerate(summary_df.iterrows(), 1):
    print(f"{idx:<6} {row['Station']:<25} {row['Mean_Correlation']:<12.4f} {row['Max_Abs_Correlation']:<12.4f} {row['Significant_Count']:<12} {row['Predictiveness_Score_Rounded']:<20}")

# Save detailed results for each station
output_folder = r'c:\Users\yoyo7\PycharmProjects\Data_Project\avg_correlation_analysis'

# Save station-by-station detailed results
detailed_results_list = []
for station in stations:
    for target in target_columns:
        if target in all_correlations[station]:
            detailed_results_list.append({
                'Station': station,
                'Target': target,
                'Correlation': all_correlations[station][target],
                'P_Value': p_values.get(target, np.nan)
            })

detailed_df = pd.DataFrame(detailed_results_list)
detailed_csv = os.path.join(output_folder, 'station_by_target_correlations.csv')
detailed_df.to_csv(detailed_csv, index=False)
print(f"\nDetailed station-by-target correlations saved to: {detailed_csv}")

# Save summary
summary_csv = os.path.join(output_folder, 'station_predictiveness_summary.csv')
summary_df.to_csv(summary_csv, index=False)
print(f"Station predictiveness summary saved to: {summary_csv}")

# Create a pivot table - stations vs targets
pivot_csv = os.path.join(output_folder, 'station_target_correlation_matrix.csv')
pivot_data = []
for station in stations:
    row_data = {'Station': station}
    for target in target_columns:
        row_data[target] = all_correlations[station].get(target, np.nan)
    pivot_data.append(row_data)

pivot_df = pd.DataFrame(pivot_data)
pivot_df.to_csv(pivot_csv, index=False)
print(f"Correlation matrix (stations x targets) saved to: {pivot_csv}")

print(f"\nAll analysis complete! Results saved in: {output_folder}")
