# AI Exercise 1: International Football Results Analysis

## Project Overview
This project completes AI Exercise 1, focusing on exploratory data analysis (EDA) of the International Football Results dataset (1872–2024). It includes basic exploration, goals analysis, match outcome classification, and data visualization.

## Project Structure
```
football_analysis/
│
├── data/
│   └── results.csv          # International football results dataset
│
├── notebooks/
│   └── Football_Analysis.ipynb # Jupyter Notebook with full analysis
│
├── scripts/
│   └── analysis.py          # Python script for automated analysis
│
├── plots/                   # Generated visualizations
│   ├── goals_histogram.png
│   ├── match_outcomes.png
│   └── top_10_winners.png
│
├── README.md                # Project documentation
└── requirements.txt         # Python dependencies
```

## Key Findings

### Basic Exploration
- **Total Matches**: 49,287 matches recorded.
- **Time Span**: Data ranges from 1872 to 2024.
- **Unique Countries**: 269 different countries have hosted matches.
- **Most Frequent Home Team**: Brazil.

### Goals Analysis
- **Average Goals**: 2.94 goals per match.
- **Highest Scoring Match**: Australia vs American Samoa (31-0).
- **Goal Location**: Significantly more goals are scored by home teams (86,426) compared to away teams (58,192).
- **Most Common Score**: 2 total goals is the most frequent outcome.

### Match Results & Home Advantage
- **Home Win Percentage**: 48.91%.
- **Home Advantage**: Confirmed. Home wins (24,106) far exceed away wins (13,912).
- **Most Successful Team**: Brazil holds the record for the most historical wins.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run analysis script: `python scripts/analysis.py`
3. View detailed analysis in `notebooks/Football_Analysis.ipynb`.

