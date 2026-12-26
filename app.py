
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# 1. Download and load online dataset
DATA_URLS = [
    "https://raw.githubusercontent.com/SANKETKISHU/Loan_Approval_Prediction/main/Training%20Dataset.csv",
    "https://raw.githubusercontent.com/dsrscientist/DSData/master/loan_prediction.csv"
]

def load_dataset():
    for url in DATA_URLS:
        try:
            data = pd.read_csv(url)
            if "Loan_Status" in data.columns:
                return data
        except Exception:
            continue

    raise RuntimeError(
        "Dataset download failed. Check your internet connection."
    )


# 2. Load dataset
data = load_dataset()

# 3. Select useful features
features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Self_Employed",
    "Property_Area"
]

X = data[features].copy()
y = data["Loan_Status"].astype(str).str.strip().map(
    {"Y": 1, "N": 0}
)

# Remove invalid target rows
valid = y.notna()
X = X.loc[valid]
y = y.loc[valid].astype(int)

numeric_features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

categorical_features = [
    "Self_Employed",
    "Property_Area"
]

# 4. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 5. Machine Learning model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    ))
])

# 6. Split dataset and train
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

# 7. Calculate test accuracy
test_predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, test_predictions) * 100


# 8. Home page
@app.route("/")
def home():
    return render_template("index.html")


# 9. About page
@app.route("/about")
def about():
    return render_template(
        "about.html",
        accuracy=round(accuracy, 2),
        records=len(data)
    )


# 10. Prediction page
@app.route("/predict", methods=["GET", "POST"])
def predict():

    result = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            applicant_income = float(
                request.form["applicant_income"]
            )
            coapplicant_income = float(
                request.form["coapplicant_income"]
            )
            loan_amount = float(
                request.form["loan_amount"]
            )
            loan_term = float(
                request.form["loan_term"]
            )
            credit_history = int(
                request.form["credit_history"]
            )

            self_employed = request.form["self_employed"]
            property_area = request.form["property_area"]

            # Validate input
            if min(
                applicant_income,
                coapplicant_income,
                loan_amount,
                loan_term
            ) < 0:
                raise ValueError("Values cannot be negative.")

            if applicant_income <= 0 or loan_amount <= 0 or loan_term <= 0:
                raise ValueError("Enter valid positive values.")

            if credit_history not in [0, 1]:
                raise ValueError("Invalid credit history.")

            if self_employed not in ["Yes", "No"]:
                raise ValueError("Invalid employment selection.")

            if property_area not in [
                "Urban", "Semiurban", "Rural"
            ]:
                raise ValueError("Invalid property area.")

            # Prepare applicant data
            applicant = pd.DataFrame([{
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_term,
                "Credit_History": credit_history,
                "Self_Employed": self_employed,
                "Property_Area": property_area
            }])

            # Predict
            prediction = model.predict(applicant)[0]

            probabilities = model.predict_proba(applicant)[0]
            probability = round(
                float(probabilities[1]) * 100, 2
            )

            if prediction == 1:
                result = "Approved"
            else:
                result = "Not Approved"

        except (ValueError, KeyError, TypeError):
            error = "Please enter valid details in all fields."

    return render_template(
        "predict.html",
        result=result,
        probability=probability,
        error=error
    )


# 11. Run application
if __name__ == "__main__":
    app.run(debug=True)
