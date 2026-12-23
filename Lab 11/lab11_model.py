
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load processed dataset
df = pd.read_csv("insurance_cleaned.csv")

# Select X and y
X = df.drop("charges", axis=1)
y = df["charges"]

# 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model: Random Forest Regression")
print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))
print("MAE:", mae)
print("RMSE:", rmse)
print("R-Squared:", r2)

# Save trained model
joblib.dump(model, "insurance_model.pkl")

# Load model and make a prediction
loaded_model = joblib.load("insurance_model.pkl")
print("Sample Prediction:", loaded_model.predict(X_test.iloc[[0]])[0])
print("Model Saved Successfully!")
