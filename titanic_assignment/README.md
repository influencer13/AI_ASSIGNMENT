# AI Assignment 2: Titanic Dataset Analysis

## Project Overview
This project addresses AI Assignment 2, focusing on building a predictive model for Titanic survival. It involves comprehensive data cleaning, feature engineering, and feature selection on the Titanic dataset. The work is structured into modular Python scripts and a Jupyter Notebook for exploration and visualization, adhering to best practices for machine learning project organization.

## Project Structure
```
titanic_assignment/
│
├── data/
│ ├── train.csv
│ ├── test.csv
│ ├── train_cleaned.csv
│ ├── train_engineered.csv
│ └── feature_importance.csv
│
├── notebooks/
│ └── Titanic_Feature_Engineering.ipynb
│
├── scripts/
│ ├── data_cleaning.py
│ ├── feature_engineering.py
│ └── feature_selection.py
│
├── README.md
└── requirements.txt
```

## How to Run the Project

1.  **Clone the repository**:
    ```bash
    git clone <YOUR_REPOSITORY_URL>
    cd titanic_assignment
    ```
2.  **Set up a virtual environment (recommended)**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
4.  **Run the data processing scripts**:
    Navigate to the `scripts` directory and run the Python scripts in order:
    ```bash
    cd scripts
    python3 data_cleaning.py
    python3 feature_engineering.py
    python3 feature_selection.py
    cd ..
    ```
5.  **Explore the Jupyter Notebook**:
    Launch Jupyter Notebook from the project root and open `notebooks/Titanic_Feature_Engineering.ipynb` to see the detailed analysis, visualizations, and explanations.
    ```bash
    jupyter notebook
    ```

## Key Observations and Decisions

### Data Cleaning Decisions (Part 1)
-   **Missing Values**:
    -   `Age`: Imputed with the **median** value to handle skewness and preserve the distribution.
    -   `Embarked`: Imputed with the **mode** (most frequent value) as it's a categorical feature with few missing entries.
    -   `Cabin`: Due to a high percentage of missing values, a new binary feature `HasCabin` was created (1 if Cabin is present, 0 otherwise). The original `Cabin` column was then effectively ignored for direct use.
-   **Outlier Handling**:
    -   `Fare`: Outliers were identified and **capped at the 99th percentile** to mitigate the impact of extreme values without removing potentially valuable data points.
-   **Data Consistency**:
    -   `Sex`: Converted to lowercase to ensure uniformity.
    -   **Duplicates**: Any duplicate rows in the dataset were identified and removed to maintain data integrity.

### Features Engineered (Part 2)
-   **`FamilySize`**: Created by summing `SibSp` (siblings/spouses aboard) and `Parch` (parents/children aboard) and adding 1 (for the passenger themselves). This feature represents the total number of family members.
-   **`IsAlone`**: A binary feature derived from `FamilySize`, indicating whether a passenger was traveling alone (1 if `FamilySize` is 1, else 0).
-   **`Title`**: Extracted from the `Name` column (e.g., Mr, Mrs, Miss). Rare titles were grouped into a single 'Rare' category to reduce cardinality and improve model generalization.
-   **`Deck`**: Extracted from the first letter of the `Cabin` column. Missing `Cabin` values were assigned 'U' for Unknown. This feature captures potential information about passenger class and location on the ship.
-   **`AgeGroup`**: Categorized `Age` into ordinal bins (Child, Teen, Adult, Senior) to capture non-linear relationships and simplify the feature.
-   **`FarePerPerson`**: Calculated as `Fare` divided by `FamilySize`, providing a normalized fare value that might better reflect economic status.
-   **Categorical Encoding**: `Sex`, `Embarked`, `Title`, `AgeGroup`, and `Deck` were one-hot encoded to convert them into a numerical format suitable for machine learning models.
-   **Feature Transformations**:
    -   `Fare_Log`: The `Fare` feature was log-transformed (`np.log1p`) to address its skewed distribution, making it more Gaussian-like and improving model performance.

### Feature Selection (Part 3)
-   **Methodology**: Feature importance was determined using a **Random Forest Classifier**. This tree-based model inherently provides a measure of how much each feature contributes to the prediction accuracy.
-   **Selected Features**: The top 10 most important features identified by the Random Forest model were selected for the final dataset. These include `Age`, `Fare`, `Fare_Log`, `FarePerPerson`, `Pclass`, `HasCabin`, `FamilySize`, `SibSp`, `Parch`, and `IsAlone`.
-   **Justification**: Features with higher importance scores are retained as they are deemed more influential in predicting survival. This step helps in reducing model complexity, preventing overfitting, and improving interpretability.

