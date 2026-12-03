
# Task 2: Train a Linear Regression Model
# Enhanced Version with Extra Features

# Step 1: Import required libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Create the dataset
data = {
    'Hours': [2, 3, 4, 5, 6, 7, 8, 9, 1, 3.5],
    'Score': [40, 50, 55, 65, 70, 80, 90, 95, 30, 52]
}

df = pd.DataFrame(data)

print("===== STUDENT SCORE PREDICTION =====")
print("\nDataset:")
print(df)

# Step 3: Separate Features (X) and Target (y)
X = df[['Hours']]
y = df['Score']

# Step 4: Split data into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data size:", len(X_train))
print("Testing data size:", len(X_test))

# Step 5: Create the Linear Regression model
model = LinearRegression()

# Step 6: Train the model
model.fit(X_train, y_train)

# Step 7: Print slope and intercept
print("\n===== MODEL PARAMETERS =====")
print(f"Slope (Coefficient): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

# Step 8: Predict scores for testing data
y_pred = model.predict(X_test)

# Step 9: Display actual vs predicted scores
comparison = pd.DataFrame({
    'Hours Studied': X_test['Hours'].values,
    'Actual Score': y_test.values,
    'Predicted Score': y_pred.round(2)
})

print("\n===== ACTUAL VS PREDICTED SCORES =====")
print(comparison.to_string(index=False))

# Step 10: Evaluate model performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R2 Score: {r2:.2f}")

# Step 11: Interactive user input prediction
print("\n===== INTERACTIVE PREDICTION =====")

while True:
    try:
        hours = float(input(
            "\nEnter the number of study hours (or -1 to exit): "
        ))

        if hours == -1:
            print("Thank you for using the prediction system!")
            break

        if hours < 0:
            print("Please enter a positive number of hours.")
            continue

        new_hours = pd.DataFrame({'Hours': [hours]})
        predicted_score = model.predict(new_hours)[0]

        print(f"Predicted Exam Score: {predicted_score:.2f}")

        if predicted_score > 100:
            print("Note: Prediction exceeds the 0-100 score scale.")
        elif predicted_score < 0:
            print("Note: Prediction is below the 0-100 score scale.")

    except ValueError:
        print("Invalid input! Please enter a numeric value.")

# Step 12: Visualize the regression line
plt.figure(figsize=(8, 5))

# Actual data points
plt.scatter(
    X['Hours'],
    y,
    label='Actual Scores'
)

# Best-fit regression line
line_hours = pd.DataFrame({
    'Hours': sorted(X['Hours'].tolist())
})

line_scores = model.predict(line_hours)

plt.plot(
    line_hours['Hours'],
    line_scores,
    label='Regression Line'
)

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Linear Regression: Study Hours vs Exam Scores")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
