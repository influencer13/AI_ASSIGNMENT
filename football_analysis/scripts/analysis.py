import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create directory for plots
os.makedirs('../plots', exist_ok=True)

# Step 1: Load the CSV
df = pd.read_csv("../data/results.csv")

# Basic Exploration
print("--- Basic Exploration ---")
# 1. How many matches are in the dataset?
num_matches = df.shape[0]
print(f"1. Number of matches: {num_matches}")

# 2. What is the earliest and latest year in the data?
df['date'] = pd.to_datetime(df['date'])
earliest_year = df['date'].dt.year.min()
latest_year = df['date'].dt.year.max()
print(f"2. Earliest year: {earliest_year}, Latest year: {latest_year}")

# 3. How many unique countries are there?
unique_countries = df['country'].nunique()
print(f"3. Number of unique countries: {unique_countries}")

# 4. Which team appears most frequently as home team?
top_home_team = df['home_team'].value_counts().idxmax()
print(f"4. Most frequent home team: {top_home_team}")

# Goals Analysis
print("\n--- Goals Analysis ---")
df["total_goals"] = df["home_score"] + df["away_score"]

# 5. What is the average number of goals per match?
avg_goals = df["total_goals"].mean()
print(f"5. Average goals per match: {avg_goals:.2f}")

# 6. What is the highest scoring match?
highest_scoring_match = df.loc[df['total_goals'].idxmax()]
print(f"6. Highest scoring match: {highest_scoring_match['home_team']} vs {highest_scoring_match['away_team']} ({highest_scoring_match['total_goals']} goals)")

# 7. Are more goals scored at home or away?
total_home_goals = df['home_score'].sum()
total_away_goals = df['away_score'].sum()
more_goals = "Home" if total_home_goals > total_away_goals else "Away"
print(f"7. More goals scored at: {more_goals} (Home: {total_home_goals}, Away: {total_away_goals})")

# 8. What is the most common total goals value?
most_common_goals = df["total_goals"].mode()[0]
print(f"8. Most common total goals: {most_common_goals}")

# Match Results
print("\n--- Match Results ---")
def match_result(row):
    if row["home_score"] > row["away_score"]:
        return "Home Win"
    elif row["home_score"] < row["away_score"]:
        return "Away Win"
    else:
        return "Draw"

df["result"] = df.apply(match_result, axis=1)

# 9. What percentage of matches are home wins?
home_win_pct = (df['result'] == 'Home Win').mean() * 100
print(f"9. Percentage of home wins: {home_win_pct:.2f}%")

# 10. Does home advantage exist?
# Home advantage exists if Home Wins > Away Wins
home_wins = (df['result'] == 'Home Win').sum()
away_wins = (df['result'] == 'Away Win').sum()
home_advantage = "Yes" if home_wins > away_wins else "No"
print(f"10. Does home advantage exist? {home_advantage} (Home Wins: {home_wins}, Away Wins: {away_wins})")

# 11. Which country has the most wins historically?
# We need to count wins for each team (both home and away)
home_wins_df = df[df['result'] == 'Home Win']['home_team'].value_counts()
away_wins_df = df[df['result'] == 'Away Win']['away_team'].value_counts()
total_wins = home_wins_df.add(away_wins_df, fill_value=0).sort_values(ascending=False)
top_winner = total_wins.idxmax()
print(f"11. Team with most wins historically: {top_winner}")

# Visualization
print("\n--- Generating Visualizations ---")

# Histogram of goals
plt.figure(figsize=(10, 6))
df["total_goals"].hist(bins=15)
plt.title("Distribution of Goals Per Match")
plt.xlabel("Total Goals")
plt.ylabel("Frequency")
plt.savefig('../plots/goals_histogram.png')
plt.close()

# Bar chart of match outcomes
plt.figure(figsize=(10, 6))
df["result"].value_counts().plot(kind='bar')
plt.title("Match Outcomes")
plt.xlabel("Result")
plt.ylabel("Number of Matches")
plt.savefig('../plots/match_outcomes.png')
plt.close()

# Top 10 teams by total wins
plt.figure(figsize=(12, 6))
total_wins.head(10).plot(kind='bar')
plt.title("Top 10 Teams by Total Wins")
plt.xlabel("Team")
plt.ylabel("Total Wins")
plt.savefig('../plots/top_10_winners.png')
plt.close()

print("Visualizations saved in 'plots/' directory.")
