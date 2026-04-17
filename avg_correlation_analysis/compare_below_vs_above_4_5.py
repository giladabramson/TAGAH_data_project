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

# 3 target columns
targets = [
    'Social Grade – Course',
    'Social Grade – Regular Service',
    'Overall Average Soc'
]

output_folder = r'c:\Users\yoyo7\PycharmProjects\Data_Project\avg_correlation_analysis'

print("="*140)
print("COMPARISON: BELOW 4.5 vs ABOVE 4.5")
print("="*140)

results = []

for target in targets:
    print(f"\n{'='*140}")
    print(f"TARGET: {target}")
    print('='*140)
    print(f"\n{'Station':<25} {'Below 4.5 Mean':<18} {'Below 4.5 N':<15} {'Above 4.5 Mean':<18} {'Above 4.5 N':<15} {'Difference':<15} {'Better':<12}")
    print("-"*140)
    
    for station in stations:
        # Get station scores (treat NaN as 0)
        station_scores = df[station].fillna(0)
        target_values = df[target]
        
        # Below 4.5
        below = target_values[station_scores < 4.5].fillna(0)
        below_mean = below.mean()
        below_n = len(below)
        
        # Above 4.5
        above = target_values[station_scores >= 4.5].fillna(0)
        above_mean = above.mean()
        above_n = len(above)
        
        # Difference
        diff = above_mean - below_mean
        better = "ABOVE 4.5" if diff > 0 else "BELOW 4.5"
        
        print(f"{station:<25} {below_mean:<18.4f} {below_n:<15} {above_mean:<18.4f} {above_n:<15} {diff:<15.4f} {better:<12}")
        
        results.append({
            'Target': target,
            'Station': station,
            'Below_4.5_Mean': below_mean,
            'Below_4.5_N': below_n,
            'Above_4.5_Mean': above_mean,
            'Above_4.5_N': above_n,
            'Difference': diff,
            'Better_Range': better
        })

# Create dataframe
results_df = pd.DataFrame(results)

# Save
results_csv = os.path.join(output_folder, 'below_vs_above_4_5.csv')
results_df.to_csv(results_csv, index=False)

print(f"\n\nDetailed analysis saved to: {results_csv}")

# Summary by target
print("\n" + "="*140)
print("SUMMARY BY TARGET")
print("="*140)

for target in targets:
    print(f"\n{target}:")
    target_data = results_df[results_df['Target'] == target]
    
    above_count = (target_data['Better_Range'] == 'ABOVE 4.5').sum()
    below_count = (target_data['Better_Range'] == 'BELOW 4.5').sum()
    
    print(f"  ABOVE 4.5 better: {above_count}/6 stations")
    print(f"  BELOW 4.5 better: {below_count}/6 stations")
    
    if above_count > below_count:
        print(f"  -> ABOVE 4.5 is MORE PREDICTIVE")
    else:
        print(f"  -> BELOW 4.5 is MORE PREDICTIVE")

# Overall summary
print("\n" + "="*140)
print("OVERALL WINNER")
print("="*140)

overall_above = (results_df['Better_Range'] == 'ABOVE 4.5').sum()
overall_below = (results_df['Better_Range'] == 'BELOW 4.5').sum()

print(f"\nAcross all 3 targets and 6 stations:")
print(f"  ABOVE 4.5 better: {overall_above}/18 cases ({overall_above/18*100:.1f}%)")
print(f"  BELOW 4.5 better: {overall_below}/18 cases ({overall_below/18*100:.1f}%)")

if overall_above > overall_below:
    print(f"\n*** ANSWER: ABOVE 4.5 is MORE PREDICTIVE ***")
else:
    print(f"\n*** ANSWER: BELOW 4.5 is MORE PREDICTIVE ***")
