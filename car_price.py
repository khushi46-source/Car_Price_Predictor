# Car Price Predictor (Upgraded Version - No external dataset)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# -----------------------------
# 1. Create realistic synthetic dataset
# -----------------------------
np.random.seed(42)

data = {
    "year": np.random.randint(2005, 2024, 300),
    "km_driven": np.random.randint(5000, 150000, 300),
}

df = pd.DataFrame(data)

# Create a realistic price formula (simulated market logic)
df["price"] = (
    (2024 - df["year"]) * 0.6 +
    (150000 - df["km_driven"]) * 0.00002
)

df["price"] = df["price"].round(2)

print("\nSample Dataset:")
print(df.head())

# -----------------------------
# 2. Features and target
# -----------------------------
X = df[["year", "km_driven"]]
y = df["price"]

# -----------------------------
# 3. Train-test split (IMPORTANT)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train model (better algorithm)
# -----------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 5. Model evaluation
# -----------------------------
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

print("\nModel Accuracy (R2 Score):", round(accuracy, 3))

# -----------------------------
# 6. User input prediction
# -----------------------------
print("\n--- Car Price Prediction ---")

year = int(input("Enter car year (e.g. 2018): "))
km = int(input("Enter km driven: "))

# input validation
if year > 2026 or year < 1990:
    print("Invalid year entered")
    exit()

input_data = pd.DataFrame([[year, km]], columns=["year", "km_driven"])

predicted_price = model.predict(input_data)

print(f"\nEstimated Car Price: {predicted_price[0]:.2f} lakhs")
