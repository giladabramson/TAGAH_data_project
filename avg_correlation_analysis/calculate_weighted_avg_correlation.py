import pandas as pd
import numpy as np
from scipy import stats
import os

# Load the data
file_path = r'c:\Users\yoyo7\PycharmProjects\Data_Project\merged_project_data.xlsx'
df = pd.read_excel(file_path)

# Feature columns to average
feature_columns = [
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

# Define weighting function based on score
def get_weight(score):
    """
    Score 1 -> weight 0.7
    Score 4 -> weight 0.4
    Score 5 -> weight 0.35
    Linear interpolation between points
    Score > 5 -> 0.35
    """
    if pd.isna(score):
        return np.nan
    
    if score <= 1:
        return 0.7
    elif score < 4:
        # Linear from 0.7 to 0.4 between scores 1-4
        return 0.7 - (score - 1) * (0.7 - 0.4) / (4 - 1)
    elif score < 5:
        # Linear from 0.4 to 0.35 between scores 4-5
        return 0.4 - (score - 4) * (0.4 - 0.35) / (5 - 4)
    else:  # score >= 5
        return 0.35

# Create a copy of dataframe for processing
df_processed = df.copy()

# Calculate unweighted average (treating NaN as 0)
print("Calculating averages...")
df_processed['Feature_Average_Unweighted'] = df_processed[feature_columns].fillna(0).mean(axis=1)

# Calculate weighted average
def calculate_weighted_avg(row):
    """Calculate weighted average for a row"""
    values = []
    weights = []
    
    for col in feature_columns:
        val = row[col]
        if pd.isna(val):
            val = 0  # Treat NaN as 0
        
        # Get weight for this value
        weight = get_weight(val)
        if not pd.isna(weight):
            values.append(val)
            weights.append(weight)
    
    if len(values) == 0:
        return np.nan
    
    # Calculate weighted average
    weighted_avg = sum(v * w for v, w in zip(values, weights)) / sum(weights)
    return weighted_avg

df_processed['Feature_Average_Weighted'] = df_processed.apply(calculate_weighted_avg, axis=1)

print("Averages calculated for 155 persons")
print(f"\nUnweighted Average statistics:")
print(df_processed['Feature_Average_Unweighted'].describe())
print(f"\nWeighted Average statistics:")
print(df_processed['Feature_Average_Weighted'].describe())

# Calculate correlations for both versions
correlations_unweighted = {}
correlations_weighted = {}
p_values_unweighted = {}
p_values_weighted = {}

print(f"\nCalculating correlations with {len(target_columns)} target columns...")
print("=" * 100)
print(f"{'Target Column':<35} {'Unweighted r':<15} {'Weighted r':<15} {'Diff':<10}")
print("=" * 100)

for target in target_columns:
    if target in df_processed.columns:
        # Unweighted correlation
        valid_mask = ~(df_processed['Feature_Average_Unweighted'].isna() | df_processed[target].isna())
        valid_data = df_processed[valid_mask]
        
        if len(valid_data) > 1:
            corr_uw, p_uw = stats.pearsonr(valid_data['Feature_Average_Unweighted'], valid_data[target])
            correlations_unweighted[target] = corr_uw
            p_values_unweighted[target] = p_uw
        else:
            correlations_unweighted[target] = np.nan
            p_values_unweighted[target] = np.nan
        
        # Weighted correlation
        valid_mask_w = ~(df_processed['Feature_Average_Weighted'].isna() | df_processed[target].isna())
        valid_data_w = df_processed[valid_mask_w]
        
        if len(valid_data_w) > 1:
            corr_w, p_w = stats.pearsonr(valid_data_w['Feature_Average_Weighted'], valid_data_w[target])
            correlations_weighted[target] = corr_w
            p_values_weighted[target] = p_w
        else:
            correlations_weighted[target] = np.nan
            p_values_weighted[target] = np.nan
        
        # Print comparison
        corr_uw_val = correlations_unweighted[target]
        corr_w_val = correlations_weighted[target]
        
        if not np.isnan(corr_uw_val) and not np.isnan(corr_w_val):
            diff = corr_w_val - corr_uw_val
            print(f"{target:<35} {corr_uw_val:<15.4f} {corr_w_val:<15.4f} {diff:<10.4f}")
        else:
            print(f"{target:<35} {'nan':<15} {'nan':<15}")

# Create results dataframe - side by side comparison
results_df = pd.DataFrame({
    'Target_Column': list(correlations_unweighted.keys()),
    'Correlation_Unweighted': list(correlations_unweighted.values()),
    'P_Value_Unweighted': list(p_values_unweighted.values()),
    'Correlation_Weighted': list(correlations_weighted.values()),
    'P_Value_Weighted': list(p_values_weighted.values()),
})

# Calculate difference
results_df['Correlation_Difference'] = results_df['Correlation_Weighted'] - results_df['Correlation_Unweighted']

# Sort by absolute weighted correlation
results_df['Abs_Weighted_Corr'] = results_df['Correlation_Weighted'].abs()
results_df = results_df.sort_values('Abs_Weighted_Corr', ascending=False).drop('Abs_Weighted_Corr', axis=1)

# Save output folder
output_folder = r'c:\Users\yoyo7\PycharmProjects\Data_Project\avg_correlation_analysis'

# Save results
results_csv = os.path.join(output_folder, 'correlation_results_weighted_vs_unweighted.csv')
results_df.to_csv(results_csv, index=False)
print(f"\n\nComparison results saved to: {results_csv}")

# Save processed data with both averages
processed_csv = os.path.join(output_folder, 'data_with_both_averages.csv')
df_processed[['Name'] + feature_columns + ['Feature_Average_Unweighted', 'Feature_Average_Weighted'] + target_columns].to_csv(processed_csv, index=False)
print(f"Processed data saved to: {processed_csv}")

# Save weighting scheme explanation
weight_explanation = os.path.join(output_folder, 'weighting_scheme.txt')
with open(weight_explanation, 'w') as f:
    f.write("WEIGHTING SCHEME\n")
    f.write("================\n\n")
    f.write("Score -> Weight mapping:\n")
    f.write("- Score 1.0 -> Weight 0.7\n")
    f.write("- Score 1.0-4.0 -> Linear interpolation from 0.7 to 0.4\n")
    f.write("- Score 4.0 -> Weight 0.4\n")
    f.write("- Score 4.0-5.0 -> Linear interpolation from 0.4 to 0.35\n")
    f.write("- Score 5.0 -> Weight 0.35\n")
    f.write("- Score > 5.0 -> Weight 0.35\n")
    f.write("- NaN/Missing -> Treated as 0 (weight 0.7)\n\n")
    f.write("Formula:\n")
    f.write("Weighted Average = Sum(Score * Weight) / Sum(Weight)\n")

print(f"Weighting scheme explanation saved to: {weight_explanation}")

print(f"\nAll analysis complete! Results saved in: {output_folder}")
