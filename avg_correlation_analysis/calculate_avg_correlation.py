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

# Create a copy of dataframe for processing
df_processed = df.copy()

# Calculate average for each person, treating None/NaN as 0
print("Calculating average of feature columns (treating NaN as 0)...")
df_processed['Feature_Average'] = df_processed[feature_columns].fillna(0).mean(axis=1)

print(f"Feature Average calculated for {len(df_processed)} persons")
print(f"\nFeature Average statistics:")
print(df_processed['Feature_Average'].describe())

# Calculate correlations with target columns
correlations = {}
p_values = {}

print(f"\nCalculating correlations with {len(target_columns)} target columns...")

for target in target_columns:
    if target in df_processed.columns:
        # Calculate correlation and p-value
        valid_mask = ~(df_processed['Feature_Average'].isna() | df_processed[target].isna())
        valid_data = df_processed[valid_mask]
        
        if len(valid_data) > 1:
            corr, p_val = stats.pearsonr(valid_data['Feature_Average'], valid_data[target])
            correlations[target] = corr
            p_values[target] = p_val
            print(f"{target}: r={corr:.4f}, p-value={p_val:.6f}")
        else:
            correlations[target] = np.nan
            p_values[target] = np.nan
            print(f"{target}: Insufficient data")
    else:
        print(f"Warning: {target} not found in dataset")

# Create results dataframe
results_df = pd.DataFrame({
    'Target_Column': list(correlations.keys()),
    'Correlation': list(correlations.values()),
    'P_Value': list(p_values.values())
})

# Sort by correlation value (absolute)
results_df['Abs_Corr'] = results_df['Correlation'].abs()
results_df = results_df.sort_values('Abs_Corr', ascending=False).drop('Abs_Corr', axis=1)

# Save output folder
output_folder = r'c:\Users\yoyo7\PycharmProjects\Data_Project\avg_correlation_analysis'

# Save results
results_csv = os.path.join(output_folder, 'correlation_results.csv')
results_df.to_csv(results_csv, index=False)
print(f"\nCorrelation results saved to: {results_csv}")

# Save processed data with averages
processed_csv = os.path.join(output_folder, 'data_with_feature_average.csv')
df_processed[['Name'] + feature_columns + ['Feature_Average'] + target_columns].to_csv(processed_csv, index=False)
print(f"Processed data saved to: {processed_csv}")

# Save detailed summary
summary_csv = os.path.join(output_folder, 'summary_statistics.csv')
summary_data = {
    'Metric': ['Feature Average Mean', 'Feature Average Std', 'Feature Average Min', 'Feature Average Max', 'Number of Persons'],
    'Value': [
        df_processed['Feature_Average'].mean(),
        df_processed['Feature_Average'].std(),
        df_processed['Feature_Average'].min(),
        df_processed['Feature_Average'].max(),
        len(df_processed)
    ]
}
pd.DataFrame(summary_data).to_csv(summary_csv, index=False)
print(f"Summary statistics saved to: {summary_csv}")

print(f"\nAll analysis complete! Results saved in: {output_folder}")
