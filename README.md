
# California House Price Prediction using Machine Learning
# AI & ML Task 2

# Step 1: Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import mean_squared_error, r2_score
import joblib


# Step 2: Load the Dataset

data = fetch_california_housing(as_frame=True)

df = pd.concat([
    data.data,
    data.target.rename("HousePrice")
], axis=1)

print("Dataset loaded successfully!")
print(df.head())


# Step 3: Separate Features and Target Variable

X = df.drop("HousePrice", axis=1)
y = df["HousePrice"]

print("Features:")
print(X.head())

print("Target:")
print(y.head())


# Step 4: Feature Scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Feature scaling completed successfully!")
print("Scaled data shape:", X_scaled.shape)


# Step 5: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Step 6: Train Multiple Machine Learning Models

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=5)
}

print("Models created successfully!")


# Step 7: Model Evaluation and Comparison

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = r2_score(y_test, predictions)

    results[name] = {
        "RMSE": rmse,
        "R2 Score": r2
    }

results_df = pd.DataFrame(results).T

print("\nModel Performance Comparison:")
print(results_df)


# Identify Best Performing Model

best_model_name = results_df["RMSE"].idxmin()

print("\nBest Model:", best_model_name)
print(results_df.loc[best_model_name])


# Step 8: Actual vs Predicted Visualization

visual_model = LinearRegression()

visual_model.fit(X_train, y_train)

y_pred = visual_model.predict(X_test)

plt.figure(figsize=(6, 6))

plt.scatter(y_test, y_pred, alpha=0.4)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.show()


# Save Model Comparison Results

results_df.to_csv("Model_Performance_Comparison.csv", index=True)

print("Comparison table saved successfully!")


# Save Best Performing Model

best_model = models[best_model_name]

joblib.dump(best_model, "Best_House_Price_Model.pkl")

print("Best model saved successfully!")
