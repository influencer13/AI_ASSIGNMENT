import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Performs feature engineering on the Titanic dataset.
    - Creates derived features: FamilySize, IsAlone, Title, Deck, Age groups, Fare per person.
    - Categorical encoding.
    - Feature transformations (Log transform, Scaling).
    """
    df_eng = df.copy()

    # 1. Derived Features
    # FamilySize
    df_eng['FamilySize'] = df_eng['SibSp'] + df_eng['Parch'] + 1
    
    # IsAlone
    df_eng['IsAlone'] = df_eng['FamilySize'].apply(lambda x: 1 if x == 1 else 0)
    
    # Title extraction
    df_eng['Title'] = df_eng['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    # Group rare titles
    df_eng['Title'] = df_eng['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df_eng['Title'] = df_eng['Title'].replace('Mlle', 'Miss')
    df_eng['Title'] = df_eng['Title'].replace('Ms', 'Miss')
    df_eng['Title'] = df_eng['Title'].replace('Mme', 'Mrs')
    
    # Deck extraction from Cabin (using original Cabin before it was dropped or handled)
    # Since we used 'HasCabin' in cleaning, we'll re-extract from the original if available
    # For the sake of this script, we'll assume 'Cabin' was passed in
    df_eng['Deck'] = df_eng['Cabin'].str.slice(0,1).fillna('U') # 'U' for Unknown
    
    # Age groups
    bins = [0, 12, 19, 59, 120]
    labels = ['Child', 'Teen', 'Adult', 'Senior']
    df_eng['AgeGroup'] = pd.cut(df_eng['Age'], bins=bins, labels=labels)
    
    # Fare per person
    df_eng['FarePerPerson'] = df_eng['Fare'] / df_eng['FamilySize']

    # 2. Categorical Encoding
    # One-hot encode: Sex, Embarked, Title, AgeGroup
    df_eng = pd.get_dummies(df_eng, columns=['Sex', 'Embarked', 'Title', 'AgeGroup', 'Deck'], drop_first=True)

    # 3. Feature Transformations
    # Log transform Fare (handling 0 values by adding 1)
    df_eng['Fare_Log'] = np.log1p(df_eng['Fare'])
    
    return df_eng

if __name__ == "__main__":
    # Load cleaned data
    train_cleaned = pd.read_csv('../data/train_cleaned.csv')
    
    # Perform feature engineering
    # Note: We need the original 'Cabin' and 'Name' columns which are in train_cleaned
    train_engineered = engineer_features(train_cleaned)
    
    # Save engineered data
    train_engineered.to_csv('../data/train_engineered.csv', index=False)
    print("Feature engineering complete. Saved to data/train_engineered.csv")
