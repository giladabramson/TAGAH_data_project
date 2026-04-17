import pandas as pd
import numpy as np
import os

print("Starting correlation analysis...")
print(f"Current working directory: {os.getcwd()}")

# Check if file exists
if not os.path.exists('merged_project_data.xlsx'):
    print("ERROR: merged_project_data.xlsx not found!")
    print(f"Files in directory: {os.listdir('.')}")
else:
    print("File found! Loading data...")
    
    # Load the data
    df = pd.read_excel('merged_project_data.xlsx')
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Columns to exclude
    exclude_cols = ['Name', 'Gender', 'Team Name', 'Team Number', 
                    'Instructor 1', 'Instructor 2', 'Instructor 3',
                    'Questionnaire Trainee Number Soc',
                    'Selected Trainee Number\xa01 Soc', 
                    'Selected Trainee Number\xa02 Soc', 
                    'Selected Trainee Number\xa03 Soc']
    
    # Convert Total Drop to binary (1 for True, 0 for False)
    if 'Total Drop' in df.columns:
        df['Total Drop'] = df['Total Drop'].astype(bool).astype(int)
        print("'Total Drop' converted to binary (1/0)")
    
    # Fill empty values in role columns with 0
    role_columns = ['Training Commander', 'Officer', 'Course Sergeant', 
                    'Course Commander', 'Head of Department', 'Equipment Manager', 'Medic']
    for col in role_columns:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    print(f"Filled NaN values in role columns with 0")
    
    # Select only numeric columns and exclude specified columns
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.drop(columns=[col for col in exclude_cols if col in numeric_df.columns], errors='ignore')
    
    print(f"\nNumeric columns for correlation: {list(numeric_df.columns)}")
    
    # Calculate Pearson correlation
    correlation_matrix = numeric_df.corr(method='pearson')
    
    # Save to CSV
    output_path = 'feature_correlations.csv'
    correlation_matrix.to_csv(output_path)
    
    print(f"\n✓ Correlation matrix saved to: {os.path.abspath(output_path)}")
    print(f"✓ Shape of correlation matrix: {correlation_matrix.shape}")
    print(f"\nFirst few rows of correlation matrix:")
    print(correlation_matrix.head())
