import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline 



# Load breast cancer dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)


# Create Logistic Regression model
model = LogisticRegression(max_iter=5000)

# Perform 5-fold cross-validation
scores = cross_val_score(model, X, y, cv=5)

print("\n5-Fold Cross-Validation Scores:")
print(scores)

print("\nMean Accuracy:", scores.mean())
print("Standard Deviation:", scores.std())


# Demonstrate data leakage
print("\n--- Data Leakage Example ---")

scaler = StandardScaler()

# Incorrect approach: Scale the entire dataset
X_scaled = scaler.fit_transform(X)

leakage_scores = cross_val_score(
    LogisticRegression(max_iter=5000),
    X_scaled,
    y,
    cv=5
)

print("Accuracy with data leakage:", leakage_scores.mean())

# Correct approach: Scale data inside a Pipeline
print("\n--- Correct Scaling Approach ---")

pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

correct_scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5
)

print("Accuracy without data leakage:", correct_scores.mean())


# Machine Learning Problem Types
print("\n--- Machine Learning Problem Types ---")

problems = {
    "Spam Detection": "Supervised Learning",
    "Customer Segmentation": "Unsupervised Learning",
    "House Price Prediction": "Supervised Learning",
    "Anomaly Detection": "Usually Unsupervised Learning"
}

for problem, category in problems.items():
    print(problem, ":", category)


# Machine Learning Workflow
print("\n--- Machine Learning Workflow ---")

workflow = [
    "1. Collect Data",
    "2. Clean Data",
    "3. Split Data",
    "4. Train Model",
    "5. Evaluate Model",
    "6. Improve Model",
    "7. Deploy Model"
]

for step in workflow:
    print(step)



    # Bonus: Target Leakage
print("\n--- Bonus: Target Leakage ---")

print(
    "Target leakage occurs when a model uses information "
    "that would not be available at prediction time."
)

print(
    "For example, cancelled_date in customer churn data "
    "can reveal whether a customer has already cancelled."
)

print(
    "Using cancelled_date to predict churn gives misleading "
    "accuracy because the model is using future information."
)