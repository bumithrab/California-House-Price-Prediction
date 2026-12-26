# 🏡 California House Price Prediction using Machine Learning

## 📌 Project Overview

This project focuses on building a Machine Learning model to predict median house values using the California Housing Dataset.

The project explores data preprocessing, feature scaling, training multiple regression algorithms, and evaluating their performance to identify the best-performing model.

## 🎯 Objective

To develop an enhanced House Price Prediction system by:
- Preparing data for Machine Learning.
- Applying feature scaling techniques.
- Training multiple regression models.
- Comparing model performance using evaluation metrics.
- Selecting the best-performing model.

## 📂 Dataset Description

**Dataset:** California Housing Dataset

The dataset is obtained directly from the Scikit-learn library using `fetch_california_housing()`.

- Total records: 20,640
- Input features: 8
- Target variable: Median House Value

### Input Features
- MedInc – Median Income
- HouseAge – House Age
- AveRooms – Average Rooms
- AveBedrms – Average Bedrooms
- Population – Population
- AveOccup – Average Occupancy
- Latitude – Geographic Latitude
- Longitude – Geographic Longitude

## 🛠️ Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## ⚙️ Implementation Steps

1. Importing required libraries.
2. Loading the California Housing Dataset.
3. Separating input features and target variable.
4. Applying Feature Scaling using StandardScaler.
5. Splitting the dataset into 80% training and 20% testing data.
6. Training multiple regression models.
7. Evaluating and comparing model performance.
8. Visualizing Actual vs Predicted House Prices.

## 🤖 Machine Learning Models

Three regression algorithms were implemented:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regressor

## 📊 Model Performance Comparison

| Model | RMSE | R² Score |
|---|---:|---:|
| Linear Regression | 0.745581 | 0.575788 |
| Ridge Regression | 0.745554 | 0.575819 |
| Decision Tree | 0.724234 | 0.599732 |

### Best Performing Model

**Decision Tree Regressor**

- RMSE: 0.724234
- R² Score: 0.599732

The Decision Tree Regressor achieved the lowest RMSE and highest R² score among the three tested models.

## 📈 Visualization

An Actual vs Predicted House Prices scatter plot was generated to visually compare the predicted values with the actual values.

## 🏁 Conclusion

This project demonstrates the application of Machine Learning techniques in house price prediction.

By comparing three regression algorithms, the Decision Tree Regressor was identified as the best-performing model based on the obtained RMSE and R² scores.

The project provided practical experience in data preprocessing, feature scaling, model training, evaluation, and visualization.

## 📁 Project Files

- `AI_ML_Task2_Model_Comparison.ipynb` – Complete implementation.
- `Model_Performance_Comparison.csv` – Model evaluation results.
- `Task2_House_Price_Prediction_Report.pdf` – Project report.

## 👩‍💻 Author

CSE Student | Machine Learning Enthusiast
