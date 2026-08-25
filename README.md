# CreditWise Loan System - Hackathon Demo

## Setup
```
pip install -r requirements.txt
```

## Train the model (only needed once, artifacts are already included)
```
python train_model.py
```
This reads loan_approval_data.csv, reproduces the exact preprocessing
pipeline from your notebook, trains Logistic Regression (the best
performer: 87.5% accuracy, 0.797 F1), and saves these files:
- model.pkl, scaler.pkl, ohe.pkl, edu_le.pkl, target_le.pkl
- feature_columns.pkl, ohe_cols.pkl, numeric_means.pkl

## Run the website
```
python app.py
```
Then open http://127.0.0.1:5000 in your browser.

## How it works
- `templates/index.html` - the applicant form + results page (Bootstrap)
- `app.py` - Flask backend. Loads the saved model/encoders once at
  startup, applies the SAME preprocessing steps used in training to
  each form submission, and returns Approved/Rejected + confidence +
  top 3 reasons (derived from the logistic regression coefficients,
  a lightweight stand-in for full SHAP given time constraints).
- `train_model.py` - retrain from scratch any time your CSV changes.

## Demo tips
- Try a strong applicant (high income, credit score 750+, low DTI
  ~0.2) to show an Approved result.
- Try a weak applicant (low income, credit score <600, DTI 0.5+) to
  show a Rejected result with different reasons.
- Point out that the reasons update per-applicant, not a static list -
  this is what makes it "explainable," which directly answers the
  problem statement's complaint about the manual process being
  "biased & inconsistent."
