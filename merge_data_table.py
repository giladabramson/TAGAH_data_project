import pandas as pd

# 1. Load your datasets
proj_df = pd.read_excel(
    'project_ready_data_numeric.xlsx',
    engine='openpyxl'      # ensure you have openpyxl installed
)
socio_df = pd.read_csv('sociometric_scores_final.csv')

# 2. Inspect to confirm the key column
print("Project data columns:", proj_df.columns.tolist())
print("Sociometric data columns:", socio_df.columns.tolist())

# 3. Merge on the 'Name' column
#    Adjust left_on/right_on if the column has a different name in one of your files
merged_df = pd.merge(
    proj_df,
    socio_df,
    on='Name',
    how='left'            # or 'inner' if you only want rows present in both
)

# 4. (Optional) Report how many matched
matched = merged_df['Name'].notna().sum()
print(f"Merged dataframe has {len(merged_df)} rows; {matched} had matching sociometric scores.")

# 5. Save the result
merged_df.to_excel('merged_project_data.xlsx', index=False, engine='openpyxl')
print("Saved merged file → merged_project_sociometric.xlsx")
