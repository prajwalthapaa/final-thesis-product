import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score
)
import numpy as np

# Load dataset
df = pd.read_csv("synthetic_catch_out_data.csv")

# Create binary target for classification
df['Is_Catch'] = df['Wicket_Type'].apply(lambda x: 1 if x == 'caught' else 0)

# --- COMMON FEATURE PREPROCESSING ---
features = ['Over', 'Ball', 'Batsman', 'Bowler', 'Fielder', 'Venue', 'Pitch_Type', 'Weather']
df_model = df[features + ['Is_Catch']].dropna()

# Encode categorical features
le_dict = {}
for col in ['Batsman', 'Bowler', 'Fielder', 'Venue', 'Pitch_Type', 'Weather']:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    le_dict[col] = le  # Save encoders if needed for inference

# ---------------------- 🔷 CLASSIFICATION MODEL ----------------------
X_class = df_model.drop(columns=['Is_Catch'])
y_class = df_model['Is_Catch']

Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(Xc_train, yc_train)
y_pred_class = clf.predict(Xc_test)

print("Classification Model Evaluation")
print(confusion_matrix(yc_test, y_pred_class))
print(classification_report(yc_test, y_pred_class))
print("Accuracy:", accuracy_score(yc_test, y_pred_class))

# ---------------------- 🔷 REGRESSION MODEL ----------------------

# Aggregate to match level for regression
df_reg = df.groupby('Match_ID').agg({
    'Over': 'max',
    'Venue': 'first',
    'Pitch_Type': 'first',
    'Weather': 'first',
    'Is_Catch': 'sum'  # total catches
}).reset_index().rename(columns={'Is_Catch': 'Total_Catches'})

# Encode categorical again
for col in ['Venue', 'Pitch_Type', 'Weather']:
    le = LabelEncoder()
    df_reg[col] = le.fit_transform(df_reg[col])

X_reg = df_reg.drop(columns=['Match_ID', 'Total_Catches'])
y_reg = df_reg['Total_Catches']

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(Xr_train, yr_train)
y_pred_reg = reg.predict(Xr_test)

print("\nRegression Model Evaluation")
print("MAE:", mean_absolute_error(yr_test, y_pred_reg))
print("RMSE:", np.sqrt(mean_squared_error(yr_test, y_pred_reg)))
print("R² Score:", r2_score(yr_test, y_pred_reg))
