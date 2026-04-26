import pandas as pd
import numpy as np

def clean_data(df):
    """
    Performs data cleaning on the Titanic dataset.
    - Handles missing values for Age, Cabin, and Embarked.
    - Fixes data consistency issues.
    - Removes duplicates.
    """
    df_cleaned = df.copy()

    # 1. Missing Value Handling
    # Age: Impute with median
    df_cleaned['Age'] = df_cleaned['Age'].fillna(df_cleaned['Age'].median())
    
    # Embarked: Impute with mode
    df_cleaned['Embarked'] = df_cleaned['Embarked'].fillna(df_cleaned['Embarked'].mode()[0])
    
    # Cabin: Too many missing values, create an indicator for presence
    df_cleaned['HasCabin'] = df_cleaned['Cabin'].apply(lambda x: 0 if pd.isna(x) else 1)
    
    # 2. Outlier Handling (Fare)
    # Capping outliers at the 99th percentile
    fare_cap = df_cleaned['Fare'].quantile(0.99)
    df_cleaned['Fare'] = df_cleaned['Fare'].clip(upper=fare_cap)

    # 3. Data Consistency
    # Ensure 'Sex' is consistent (though usually clean in this dataset)
    df_cleaned['Sex'] = df_cleaned['Sex'].str.lower()
    
    # Remove duplicates
    df_cleaned = df_cleaned.drop_duplicates()
    
    return df_cleaned

if __name__ == "__main__":
    # Load dataset
    train_df = pd.read_csv('../data/train.csv')
    
    # Clean data
    train_cleaned = clean_data(train_df)
    
    # Save cleaned data
    train_cleaned.to_csv('../data/train_cleaned.csv', index=False)
    print("Data cleaning complete. Saved to data/train_cleaned.csv")
