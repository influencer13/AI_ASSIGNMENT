import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def select_features(df):
    """
    Performs feature selection using Random Forest importance.
    """
    # Prepare data (drop non-numeric and target)
    X = df.select_dtypes(include=[np.number]).drop(['Survived', 'PassengerId'], axis=1, errors='ignore')
    y = df['Survived']
    
    # Train Random Forest to get importance
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Get feature importance
    importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    # Select top features (e.g., top 10)
    selected_features = importances.head(10)['Feature'].tolist()
    
    return selected_features, importances

if __name__ == "__main__":
    # Load engineered data
    train_engineered = pd.read_csv('../data/train_engineered.csv')
    
    # Select features
    selected, importance_df = select_features(train_engineered)
    
    print("Top 10 Selected Features:")
    print(selected)
    
    # Save selection results
    importance_df.to_csv('../data/feature_importance.csv', index=False)
    print("Feature selection complete. Results saved to data/feature_importance.csv")
