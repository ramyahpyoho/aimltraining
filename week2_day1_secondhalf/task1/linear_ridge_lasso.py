
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

# 1. Load diabetes dataset
diabetes = load_diabetes(as_frame=True)

X = diabetes.data
y = diabetes.target

print("Dataset Shape:", X.shape)

# 2. Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# 3. Create regression models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

results = []

# 4. Train models and calculate RMSE
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    zero_coefficients = np.sum(model.coef_ == 0)

    results.append({
        "Model": name,
        "Test RMSE": rmse,
        "Number of zero coefficients": zero_coefficients
    })

# 5. Print 5 largest Linear Regression coefficients
linear_model = models["Linear Regression"]

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": linear_model.coef_
})

coefficients["Absolute Value"] = coefficients["Coefficient"].abs()

largest_coefficients = coefficients.sort_values(
    by="Absolute Value", ascending=False
).head(5)

print("\n5 Largest Linear Regression Coefficients:")
print(largest_coefficients[["Feature", "Coefficient"]])


# Compare coefficients across all three models
coefficient_comparison = pd.DataFrame({
    "Feature": X.columns,
    "Linear Regression": models["Linear Regression"].coef_,
    "Ridge": models["Ridge"].coef_,
    "Lasso": models["Lasso"].coef_
})

print("\nCoefficient Comparison:")
print(coefficient_comparison.to_string(index=False))


# 6. Compare model results
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.to_string(index=False))

# 7. Explain coefficient interpretation
print("\nCoefficient Interpretation:")
print("1. A coefficient shows how much the target changes when a feature increases by one unit.")
print("2. A positive coefficient indicates an increase in the predicted target.")
print("3. A negative coefficient indicates a decrease in the predicted target.")
