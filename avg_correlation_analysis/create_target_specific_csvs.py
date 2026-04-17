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

# 3 target columns only
targets = [
    'Social Grade – Course',
    'Social Grade – Regular Service',
    'Overall Average Soc'
]

output_folder = r'c:\Users\yoyo7\PycharmProjects\Data_Project\avg_correlation_analysis'

print("="*140)
print("PREDICTIVENESS ANALYSIS FOR 3 TARGETS")
print("="*140)

# For each target, create detailed analysis
for target in targets:
    print(f"\n\n{'='*140}")
    print(f"TARGET: {target}")
    print('='*140)
    
    results = []
    
    for station in stations:
        print(f"\n{station}:")
        
        # Get station scores (treat NaN as 0)
        station_scores = df[station].fillna(0)
        target_values = df[target]
        
        # Calculate correlation
        valid_mask = ~(station_scores.isna() | target_values.isna())
        valid_station = station_scores[valid_mask]
        valid_target = target_values[valid_mask]
        
        if len(valid_station) > 1 and valid_station.std() > 0:
            try:
                corr, p_val = stats.pearsonr(valid_station, valid_target)
            except:
                corr = np.nan
                p_val = np.nan
        else:
            corr = np.nan
            p_val = np.nan
        
        # Low vs High analysis
        low_data = target_values[station_scores <= 2].fillna(0)
        high_data = target_values[station_scores >= 5].fillna(0)
        
        low_mean = low_data.mean() if len(low_data) > 0 else np.nan
        high_mean = high_data.mean() if len(high_data) > 0 else np.nan
        low_n = len(low_data)
        high_n = len(high_data)
        
        # Score ranges
        bins = [0, 2, 3, 4, 5, 10]
        labels = ['Low (0-2)', 'Med-Low (2-3)', 'Medium (3-4)', 'Med-High (4-5)', 'High (5+)']
        score_bins = pd.cut(station_scores, bins=bins, labels=labels, right=False)
        
        # Calculate mean for each bin
        bin_means = []
        bin_counts = []
        for label in labels:
            bin_data = target_values[score_bins == label]
            if len(bin_data) > 0:
                bin_means.append(bin_data.fillna(0).mean())
                bin_counts.append(len(bin_data))
            else:
                bin_means.append(np.nan)
                bin_counts.append(0)
        
        # Store result
        results.append({
            'Station': station,
            'Correlation': corr,
            'P_Value': p_val,
            'Low_Score_Mean': low_mean,
            'Low_Score_N': low_n,
            'High_Score_Mean': high_mean,
            'High_Score_N': high_n,
            'Difference_High_minus_Low': high_mean - low_mean if not (np.isnan(high_mean) or np.isnan(low_mean)) else np.nan,
            'Better_Range': 'HIGH' if (not np.isnan(high_mean) and not np.isnan(low_mean) and high_mean > low_mean) else ('LOW' if (not np.isnan(high_mean) and not np.isnan(low_mean) and high_mean < low_mean) else 'N/A'),
            'Bin_0-2_Mean': bin_means[0],
            'Bin_0-2_N': bin_counts[0],
            'Bin_2-3_Mean': bin_means[1],
            'Bin_2-3_N': bin_counts[1],
            'Bin_3-4_Mean': bin_means[2],
            'Bin_3-4_N': bin_counts[2],
            'Bin_4-5_Mean': bin_means[3],
            'Bin_4-5_N': bin_counts[3],
            'Bin_5+_Mean': bin_means[4],
            'Bin_5+_N': bin_counts[4],
        })
        
        # Print summary
        print(f"  Correlation: {corr:.4f} (p={p_val:.4f})" if not np.isnan(corr) else "  Correlation: NaN")
        print(f"  Low(0-2): Mean={low_mean:.3f} (n={low_n}), High(5+): Mean={high_mean:.3f} (n={high_n})")
        if not (np.isnan(high_mean) or np.isnan(low_mean)):
            diff = high_mean - low_mean
            print(f"  Difference: {diff:.3f} -> {'HIGH scores better' if diff > 0 else 'LOW scores better'}")
    
    # Create and save dataframe for this target
    results_df = pd.DataFrame(results)
    
    # Sort by correlation strength
    results_df['Abs_Corr'] = results_df['Correlation'].abs()
    results_df = results_df.sort_values('Abs_Corr', ascending=False).drop('Abs_Corr', axis=1)
    
    # Create filename from target name
    safe_target_name = target.replace(' – ', '_').replace(' ', '_').replace('-', '_')
    csv_filename = os.path.join(output_folder, f'predictiveness_{safe_target_name}.csv')
    
    results_df.to_csv(csv_filename, index=False)
    print(f"\nSaved: {csv_filename}")

print("\n\n" + "="*140)
print("SUMMARY")
print("="*140)
print(f"""
Created 3 CSV files, one for each target:

1. predictiveness_Social_Grade_Course.csv
2. predictiveness_Social_Grade_Regular_Service.csv
3. predictiveness_Overall_Average_Soc.csv

Each CSV contains for all 6 stations:
  - Correlation coefficient and p-value
  - Low score (0-2) vs High score (5+) comparison
  - Breakdown by 5 score bins (0-2, 2-3, 3-4, 4-5, 5+)
  - Mean target value and sample size for each range
""")

print(f"\nAll files saved to: {output_folder}")
