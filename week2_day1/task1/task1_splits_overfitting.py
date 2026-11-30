
# Week 2 - Day 1
# Task 1: Splits and the Overfitting Experiment
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load the built-in Breast Cancer dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Print dataset shape
print("Dataset Shape:", X.shape)

# Print class balance
print("\nClass Balance:")
print(pd.Series(y).value_counts())




# Split 1: 60% Training and 40% Temporary data

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Split 2: 20% Validation and 20% Testing

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Display dataset sizes

print("\nDataset Split:")
print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)



# Step 3: Train Decision Tree models

depths = [1, 3, 5, 10, None]

results = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Predict training and validation data
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    # Calculate accuracy
    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_accuracy = accuracy_score(
        y_val, val_predictions
    )

    # Store results
    results.append({
        "Depth": str(depth),
        "Train accuracy": train_accuracy,
        "Validation accuracy": val_accuracy
    })

# Display accuracy table
results_df = pd.DataFrame(results)

print("\nDecision Tree Accuracy Comparison:")
print(results_df.to_string(index=False))



# Step 4: Plot Depth vs Accuracy

plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Depth"],
    results_df["Train accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    results_df["Depth"],
    results_df["Validation accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Decision Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree - Overfitting Experiment")

plt.legend()
plt.grid(True)

# Save graph inside reports folder
os.makedirs("reports", exist_ok=True)

plt.savefig("reports/overfitting_experiment.png")
plt.show()
