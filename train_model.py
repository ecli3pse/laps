"""
CreditWise Loan System - Model Training Script
Reproduces the exact preprocessing + Logistic Regression pipeline
from credit_wise.ipynb, and saves all artifacts the Flask app needs
to make live predictions from form input.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("loan_approval_data.csv")

# ---------------------------------------------------------------
# 2. Impute missing values (same strategy as notebook)
# ---------------------------------------------------------------
categorical_cols = df.select_dtypes(include=["object"]).columns
numerical_cols = df.select_dtypes(include=["number"]).columns

num_imp = SimpleImputer(strategy="mean")
df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])

cat_imp = SimpleImputer(strategy="most_frequent")
df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

# ---------------------------------------------------------------
# 3. Drop ID column
# ---------------------------------------------------------------
df = df.drop("Applicant_ID", axis=1)

# ---------------------------------------------------------------
# 4. Label encode Education_Level and target
# ---------------------------------------------------------------
edu_le = LabelEncoder()
df["Education_Level"] = edu_le.fit_transform(df["Education_Level"])
# NOTE: fit on ["Graduate", "Not Graduate"] sorted alphabetically -> Graduate=0, Not Graduate=1

target_le = LabelEncoder()
df["Loan_Approved"] = target_le.fit_transform(df["Loan_Approved"])
# "No" -> 0, "Yes" -> 1 (alphabetical)

# ---------------------------------------------------------------
# 5. One-hot encode remaining categoricals
# ---------------------------------------------------------------
ohe_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose",
            "Property_Area", "Gender", "Employer_Category"]

ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded = ohe.fit_transform(df[ohe_cols])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols), index=df.index)

df = pd.concat([df.drop(columns=ohe_cols), encoded_df], axis=1)

# ---------------------------------------------------------------
# 6. Feature engineering (squared terms replace raw DTI/Credit Score)
# ---------------------------------------------------------------
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

X = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
y = df["Loan_Approved"]

FEATURE_COLUMNS = list(X.columns)  # exact order the model expects

# ---------------------------------------------------------------
# 7. Train/test split + scaling
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------
# 8. Train Logistic Regression (best model from the notebook)
# ---------------------------------------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("Logistic Regression Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM:\n", confusion_matrix(y_test, y_pred))

# ---------------------------------------------------------------
# 9. Save every artifact the backend needs
# ---------------------------------------------------------------
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(ohe, "ohe.pkl")
joblib.dump(edu_le, "edu_le.pkl")
joblib.dump(target_le, "target_le.pkl")
joblib.dump(FEATURE_COLUMNS, "feature_columns.pkl")
joblib.dump(ohe_cols, "ohe_cols.pkl")

# Also save numeric means (for the "importance"-style explanation logic
# in app.py, so we can say "your DTI is higher than average" etc.)
numeric_means = {
    "Applicant_Income": df["Applicant_Income"].mean(),
    "Coapplicant_Income": df["Coapplicant_Income"].mean(),
    "Age": df["Age"].mean(),
    "Dependents": df["Dependents"].mean(),
    "Existing_Loans": df["Existing_Loans"].mean(),
    "Savings": df["Savings"].mean(),
    "Collateral_Value": df["Collateral_Value"].mean(),
    "Loan_Amount": df["Loan_Amount"].mean(),
    "Loan_Term": df["Loan_Term"].mean(),
}
joblib.dump(numeric_means, "numeric_means.pkl")

print("\nAll artifacts saved: model.pkl, scaler.pkl, ohe.pkl, edu_le.pkl, "
      "target_le.pkl, feature_columns.pkl, ohe_cols.pkl, numeric_means.pkl")
print("\nFinal feature columns used by the model:")
print(FEATURE_COLUMNS)
