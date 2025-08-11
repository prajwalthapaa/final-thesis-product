import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import numpy as np

# Load the dataset
df = pd.read_csv("synthetic_catch_out_data.csv")

# Create binary column for classification
df['Is_Catch'] = df['Wicket_Type'].apply(lambda x: 1 if x == 'caught' else 0)

# ---------- CLASSIFICATION MODEL ----------
# Select features
features = ['Over', 'Ball', 'Batsman', 'Bowler', 'Fielder', 'Venue', 'Pitch_Type', 'Weather']
df_class = df[features + ['Is_Catch']].dropna()

# Label encode categorical columns
for col in ['Batsman', 'Bowler', 'Fielder', 'Venue', 'Pitch_Type', 'Weather']:
    df_class[col] = LabelEncoder().fit_transform(df_class[col])

# Split dataset
X_class = df_class.drop(columns=['Is_Catch'])
y_class = df_class['Is_Catch']
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(Xc_train, yc_train)
y_pred_class = clf.predict(Xc_test)

# Plot confusion matrix
cm = confusion_matrix(yc_test, y_pred_class)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix - Classification Model")
plt.tight_layout()
plt.show()


# ---------- REGRESSION MODEL ----------
# Aggregate data by Match_ID
df_reg = df.groupby('Match_ID').agg({
    'Over': 'max',
    'Venue': 'first',
    'Pitch_Type': 'first',
    'Weather': 'first',
    'Is_Catch': 'sum'
}).reset_index().rename(columns={'Is_Catch': 'Total_Catches'})

# Encode categorical columns
for col in ['Venue', 'Pitch_Type', 'Weather']:
    df_reg[col] = LabelEncoder().fit_transform(df_reg[col])

# Split dataset
X_reg = df_reg.drop(columns=['Match_ID', 'Total_Catches'])
y_reg = df_reg['Total_Catches']
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# Train regressor
reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(Xr_train, yr_train)
y_pred_reg = reg.predict(Xr_test)

# Plot Actual vs Predicted
plt.figure(figsize=(8, 6))
sns.scatterplot(x=yr_test, y=y_pred_reg, color='blue', alpha=0.7)
plt.plot([yr_test.min(), yr_test.max()], [yr_test.min(), yr_test.max()], '--r')
plt.xlabel("Actual Total Catches")
plt.ylabel("Predicted Total Catches")
plt.title("Regression: Actual vs Predicted Total Catch Outs")
plt.tight_layout()
plt.show()
