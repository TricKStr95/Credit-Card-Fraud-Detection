
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------
# 1. File paths
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "creditcard.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------------
# 2. Load dataset
# -----------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Check required target column
if "Class" not in df.columns:
    raise ValueError("Dataset must contain a 'Class' column.")

# -----------------------------------
# 3. Separate features and target
# -----------------------------------

X = df.drop(columns=["Class"])
y = df["Class"]

feature_names = X.columns.tolist()

print("\nFeature count:", len(feature_names))
print("Class distribution:")
print(y.value_counts())

# -----------------------------------
# 4. Split dataset (80:20)
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# -----------------------------------
# 5. Train Random Forest
# -----------------------------------

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed.")

# -----------------------------------
# 6. Make predictions
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# 7. Evaluate model
# -----------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\n========== CONFUSION MATRIX DETAILS ==========")
print("True Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive :", tp)

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
))

# -----------------------------------
# 8. Save trained model
# -----------------------------------

model_data = {
    "model": model,
    "threshold": 0.5,
    "feature_names": feature_names
}

joblib.dump(model_data, MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)

print("\nTraining and evaluation completed.")