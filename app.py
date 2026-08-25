
"""
CreditWise Loan System - Flask backend
Loads the trained model + preprocessing artifacts and serves
predictions for single applicants submitted via the web form.
"""

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------
# Load all saved artifacts once at startup
# ---------------------------------------------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
ohe = joblib.load("ohe.pkl")
edu_le = joblib.load("edu_le.pkl")
target_le = joblib.load("target_le.pkl")
FEATURE_COLUMNS = joblib.load("feature_columns.pkl")
OHE_COLS = joblib.load("ohe_cols.pkl")
NUMERIC_MEANS = joblib.load("numeric_means.pkl")

# Dropdown options shown on the form (from the training data's categories)
EMPLOYMENT_STATUS_OPTS = ["Salaried", "Self-employed", "Contract", "Unemployed"]
MARITAL_STATUS_OPTS = ["Married", "Single"]
LOAN_PURPOSE_OPTS = ["Personal", "Car", "Business", "Home", "Education"]
PROPERTY_AREA_OPTS = ["Urban", "Semiurban", "Rural"]
EDUCATION_OPTS = ["Graduate", "Not Graduate"]
GENDER_OPTS = ["Male", "Female"]
EMPLOYER_CATEGORY_OPTS = ["Private", "Government", "Unemployed", "MNC", "Business"]

# Human-readable labels for the "reasons" section
FRIENDLY_LABELS = {
    "Applicant_Income": "Applicant income",
    "Coapplicant_Income": "Co-applicant income",
    "Age": "Age",
    "Dependents": "Number of dependents",
    "Existing_Loans": "Existing loans",
    "Savings": "Savings balance",
    "Collateral_Value": "Collateral value",
    "Loan_Amount": "Loan amount requested",
    "Loan_Term": "Loan term",
    "DTI_Ratio_sq": "Debt-to-income ratio",
    "Credit_Score_sq": "Credit score",
}


def build_feature_row(form):
    """Take raw form input and produce a single-row DataFrame with the
    exact preprocessing (label encoding, one-hot encoding, feature
    engineering) used during training, in the exact column order the
    model expects."""

    raw = {
        "Applicant_Income": float(form["Applicant_Income"]),
        "Coapplicant_Income": float(form["Coapplicant_Income"]),
        "Employment_Status": form["Employment_Status"],
        "Age": float(form["Age"]),
        "Marital_Status": form["Marital_Status"],
        "Dependents": float(form["Dependents"]),
        "Credit_Score": float(form["Credit_Score"]),
        "Existing_Loans": float(form["Existing_Loans"]),
        "DTI_Ratio": float(form["DTI_Ratio"]),
        "Savings": float(form["Savings"]),
        "Collateral_Value": float(form["Collateral_Value"]),
        "Loan_Amount": float(form["Loan_Amount"]),
        "Loan_Term": float(form["Loan_Term"]),
        "Loan_Purpose": form["Loan_Purpose"],
        "Property_Area": form["Property_Area"],
        "Education_Level": form["Education_Level"],
        "Gender": form["Gender"],
        "Employer_Category": form["Employer_Category"],
    }

    row = pd.DataFrame([raw])

    # Label encode Education_Level using the fitted encoder
    row["Education_Level"] = edu_le.transform(row["Education_Level"])

    # One-hot encode the categorical columns using the fitted encoder
    encoded = ohe.transform(row[OHE_COLS])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(OHE_COLS), index=row.index)
    row = pd.concat([row.drop(columns=OHE_COLS), encoded_df], axis=1)

    # Feature engineering (same as training)
    row["DTI_Ratio_sq"] = row["DTI_Ratio"] ** 2
    row["Credit_Score_sq"] = row["Credit_Score"] ** 2
    row = row.drop(columns=["Credit_Score", "DTI_Ratio"])

    # Reorder to match training column order exactly, filling any
    # missing one-hot columns with 0 (handles unseen/edge categories)
    for col in FEATURE_COLUMNS:
        if col not in row.columns:
            row[col] = 0
    row = row[FEATURE_COLUMNS]

    return row, raw


def get_top_reasons(row_scaled, raw, n=3):
    """Use the Logistic Regression coefficients to find which features
    pushed this specific prediction the most (a lightweight, honest
    stand-in for full SHAP given the time constraints)."""
    coefs = model.coef_[0]
    contributions = coefs * row_scaled[0]

    # Pair each contribution with its column name
    pairs = list(zip(FEATURE_COLUMNS, contributions))
    # Sort by absolute contribution, descending
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    reasons = []
    for col, contrib in pairs:
        if col not in FRIENDLY_LABELS:
            continue  # skip one-hot/categorical noise, keep reasons readable
        label = FRIENDLY_LABELS[col]
        direction = "helped approval" if contrib > 0 else "hurt approval"

        # Add a plain-language comparison to the dataset average where possible
        base_col = col.replace("_sq", "")
        if base_col in raw:
            avg = NUMERIC_MEANS.get(base_col)
            if avg is not None:
                cmp = "above" if raw[base_col] > avg else "below"
                label = f"{label} ({cmp} average)"
        elif col == "DTI_Ratio_sq":
            label = f"Debt-to-income ratio of {raw['DTI_Ratio']:.2f}"
        elif col == "Credit_Score_sq":
            label = f"Credit score of {int(raw['Credit_Score'])}"

        reasons.append({"label": label, "direction": direction})
        if len(reasons) == n:
            break

    return reasons


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        employment_opts=EMPLOYMENT_STATUS_OPTS,
        marital_opts=MARITAL_STATUS_OPTS,
        purpose_opts=LOAN_PURPOSE_OPTS,
        property_opts=PROPERTY_AREA_OPTS,
        education_opts=EDUCATION_OPTS,
        gender_opts=GENDER_OPTS,
        employer_opts=EMPLOYER_CATEGORY_OPTS,
        result=None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    row, raw = build_feature_row(request.form)
    row_scaled = scaler.transform(row)

    pred = model.predict(row_scaled)[0]
    proba = model.predict_proba(row_scaled)[0]
    confidence = proba[pred] * 100

    decision = target_le.inverse_transform([pred])[0]  # "Yes" / "No"
    approved = decision == "Yes"

    reasons = get_top_reasons(row_scaled, raw, n=3)

    result = {
        "approved": approved,
        "decision_text": "Approved" if approved else "Rejected",
        "confidence": round(confidence, 1),
        "reasons": reasons,
    }

    return render_template(
        "index.html",
        employment_opts=EMPLOYMENT_STATUS_OPTS,
        marital_opts=MARITAL_STATUS_OPTS,
        purpose_opts=LOAN_PURPOSE_OPTS,
        property_opts=PROPERTY_AREA_OPTS,
        education_opts=EDUCATION_OPTS,
        gender_opts=GENDER_OPTS,
        employer_opts=EMPLOYER_CATEGORY_OPTS,
        result=result,
        form_values=request.form,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
