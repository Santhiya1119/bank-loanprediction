
# ==========================================
# LOAN APPROVAL PREDICTION
# MACHINE LEARNING MODEL TRAINING
# ==========================================

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("LOAN APPROVAL PREDICTION PROJECT")
print("--------------------------------")

# STEP 1: Load Dataset

df = pd.read_csv("dataset/loan-train.csv")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# STEP 2: Remove Loan ID

df = df.drop(columns=["Loan_ID"])

# STEP 3: Separate Input and Output

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"]

# STEP 4: Identify Columns

numeric_features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

categorical_features = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

# STEP 5: Numerical Preprocessing

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# STEP 6: Categorical Preprocessing

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# STEP 7: Combine Preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# STEP 8: Create Machine Learning Pipeline

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# STEP 9: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# STEP 10: Train Model

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# STEP 11: Prediction

y_pred = model.predict(X_test)

# STEP 12: Evaluation

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

# STEP 13: Save Model

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/loan_model.pkl")

print("\nModel Saved Successfully!")
print("Location: models/loan_model.pkl")

print("\nPROJECT TRAINING COMPLETED!")
