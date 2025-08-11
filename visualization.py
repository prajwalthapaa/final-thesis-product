import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("synthetic_catch_out_data.csv")

# Create Is_Catch column for binary classification
df['Is_Catch'] = df['Wicket_Type'].apply(lambda x: 1 if x == 'caught' else 0)

# Set style for all plots
plt.style.use('ggplot')

# 1. Bar Chart – Catch Outs per Venue
plt.figure(figsize=(10, 6))
df[df['Is_Catch'] == 1]['Venue'].value_counts().plot(kind='bar', color='skyblue')
plt.title('Catch Outs per Venue')
plt.ylabel('Number of Catches')
plt.xlabel('Venue')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Stacked Bar Chart – Wicket Types by Venue
wicket_venue_ct = pd.crosstab(df['Venue'], df['Wicket_Type']).fillna(0)
wicket_venue_ct.plot(kind='bar', stacked=True, figsize=(10, 6), colormap='tab20c')
plt.title('Wicket Types by Venue')
plt.ylabel('Count')
plt.xlabel('Venue')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. Heatmap – Catches by Batsman and Bowler
pivot_catch = pd.pivot_table(
    df[df['Is_Catch'] == 1],
    values='Is_Catch',
    index='Batsman',
    columns='Bowler',
    aggfunc='sum',
    fill_value=0
)
plt.figure(figsize=(10, 6))
sns.heatmap(pivot_catch, annot=True, cmap='YlGnBu', fmt='.0f')
plt.title('Heatmap of Catches by Batsman and Bowler')
plt.tight_layout()
plt.show()

# 4. Pie Chart – Wicket Type Distribution
wicket_counts = df['Wicket_Type'].value_counts(dropna=False)
plt.figure(figsize=(8, 8))
wicket_counts.plot(kind='pie', autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Distribution of Wicket Types')
plt.ylabel('')
plt.tight_layout()
plt.show()

# 5. Pie Chart – Catch Outs by Pitch Type
catch_pitch_counts = df[df['Is_Catch'] == 1]['Pitch_Type'].value_counts()
plt.figure(figsize=(8, 8))
catch_pitch_counts.plot(kind='pie', autopct='%1.1f%%', startangle=140, colors=sns.color_palette('Set2'))
plt.title('Catch Outs by Pitch Type')
plt.ylabel('')
plt.tight_layout()
plt.show()
