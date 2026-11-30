import pandas as pd

# Load the credit card dataset
data = pd.read_csv("creditcard.csv")

# Display the first five rows
print(data.head())

# Display dataset information
print(data.info())

# Count legitimate and fraudulent transactions
print(data["Class"].value_counts())
# Check dataset shape
print("Dataset shape:", data.shape)

# Check missing values
print("\nMissing values:")
print(data.isnull().sum().sum())

# Calculate fraud percentage
fraud_percentage = (data["Class"].sum() / len(data)) * 100

print("\nFraud percentage:", fraud_percentage)

from sklearn.model_selection import train_test_split

# Separate input features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# First split: 80% development data, 20% testing data
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Second split: training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.2,
    random_state=42,
    stratify=y_temp
)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)

# Display the split sizes
print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# Check fraud distribution in training data
print("\nTraining fraud distribution:")
print(y_train.value_counts())

# Check fraud distribution in testing data
print("\nTesting fraud distribution:")
print(y_test.value_counts())
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Create Logistic Regression model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

# Get fraud probabilities on validation data
val_prob = model.predict_proba(X_val)[:, 1]

# Test different thresholds
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

best_threshold = 0
best_f1 = 0

print("\nValidation Threshold Results:")

for threshold in thresholds:
    val_pred = (val_prob >= threshold).astype(int)

    precision = precision_score(y_val, val_pred, zero_division=0)
    recall = recall_score(y_val, val_pred, zero_division=0)
    f1 = f1_score(y_val, val_pred, zero_division=0)

    print(
        f"Threshold: {threshold} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\nBest threshold:", best_threshold)

# Final evaluation on untouched testing data
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= best_threshold).astype(int)

print("\nFinal Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFinal Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print(
    "\nPR-AUC:",
    average_precision_score(y_test, y_prob)
)

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train Random Forest
rf_model.fit(X_train, y_train)

# Evaluate on validation data
rf_prob = rf_model.predict_proba(X_val)[:, 1]
rf_pred = (rf_prob >= 0.5).astype(int)

print("\nRandom Forest Validation Results:")
print(classification_report(
    y_val,
    rf_pred,
    zero_division=0
))

print("Random Forest PR-AUC:",
      average_precision_score(y_val, rf_prob))


# Final Random Forest evaluation on test data
rf_test_prob = rf_model.predict_proba(X_test)[:, 1]
rf_test_pred = (rf_test_prob >= 0.5).astype(int)

print("\nRANDOM FOREST TEST RESULTS")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_test_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    rf_test_pred,
    zero_division=0
))

print("\nRandom Forest Test PR-AUC:")
print(average_precision_score(y_test, rf_test_prob))

import joblib

# Save the trained Random Forest model
joblib.dump(rf_model, "fraud_model.pkl")

print("\nRandom Forest model saved successfully!")


import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay
)

# Graph 1: Confusion Matrix
cm = confusion_matrix(y_test, rf_test_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
)

display.plot(cmap="Blues")
plt.title("Random Forest - Confusion Matrix")
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.show()

# Graph 2: Precision-Recall Curve
PrecisionRecallDisplay.from_predictions(
    y_test,
    rf_test_prob
)

plt.title("Random Forest - Precision Recall Curve")
plt.savefig("precision_recall_curve.png", bbox_inches="tight")
plt.show()

print("Evaluation graphs saved successfully!")


# Create an independent test dataset for dashboard testing
test_data = X_test.copy()
test_data["Class"] = y_test

test_data.to_csv("dashboard_test.csv", index=False)

print("\nIndependent dashboard test dataset saved!")
