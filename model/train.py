"""
Propensity-to-Buy Model Training
=================================
Trains a logistic regression model to predict the probability that a given
account will convert (purchase/sign). The model uses account-level features
like revenue, growth rate, tech sophistication, social signals, and
engagement history.

Why Logistic Regression:
    - Interpretable: coefficients directly show feature importance
    - Fast: trains in milliseconds on 200 records
    - Probabilistic: outputs calibrated probabilities (not just labels)
    - Auditable: sales leadership can understand and trust the scoring

Pipeline:
    1. Load synthetic account data from CSV
    2. Feature engineering (log transforms, one-hot encoding)
    3. Train/test split (80/20, stratified)
    4. Train logistic regression with L2 regularization
    5. Evaluate: accuracy, AUC, classification report
    6. Save the trained pipeline with joblib for the Streamlit app

Output:
    - model/propensity_model.joblib — serialized sklearn pipeline
    - Prints evaluation metrics to stdout
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

# ---------------------------------------------------------------------------
# Paths — resolve relative to this file so it works from any working directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "accounts.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "propensity_model.joblib"

# ---------------------------------------------------------------------------
# Feature configuration — defines which columns are numeric vs. categorical
# and which column is the target variable
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "annual_revenue_mm",
    "employee_count",
    "tech_stack_score",
    "growth_rate_pct",
    "social_signals_score",
    "engagement_history",
]

CATEGORICAL_FEATURES = [
    "industry",
    "existing_vendor",
    "region",
]

TARGET = "converted"


def load_data() -> pd.DataFrame:
    """
    Load the account dataset from CSV. If the CSV doesn't exist yet,
    generate it using the data generator.
    """
    if not DATA_PATH.exists():
        print(f"Account data not found at {DATA_PATH}. Generating...")
        # Import and run the data generator
        sys.path.insert(0, str(PROJECT_ROOT))
        from data.generate_accounts import save_accounts
        save_accounts(str(DATA_PATH))

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} accounts from {DATA_PATH}")
    return df


def build_pipeline() -> Pipeline:
    """
    Build the sklearn pipeline: preprocessing + logistic regression.

    The preprocessing step handles:
        - Numeric features: StandardScaler (zero mean, unit variance)
        - Categorical features: OneHotEncoder (sparse=False, handle_unknown='ignore')

    The classifier uses L2 regularization (C=1.0) with balanced class weights
    to handle the ~30/70 conversion rate imbalance.
    """
    # Preprocessing transformer: scales numeric features and one-hot encodes
    # categorical features in a single step
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # Drop columns not in either feature list (e.g., company_name, state)
    )

    # Full pipeline: preprocess → classify
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=1.0,                      # Regularization strength (default, moderate)
            class_weight="balanced",    # Up-weight the minority class (converted=1)
            max_iter=1000,              # Enough iterations for convergence
            random_state=42,            # Reproducibility
            solver="lbfgs",             # Default solver, works well for small datasets
        )),
    ])

    return pipeline


def train_and_evaluate() -> Pipeline:
    """
    End-to-end training: load data, split, train, evaluate, save.

    Returns the trained pipeline for immediate use (e.g., in notebooks or tests).
    """
    # Load data
    df = load_data()

    # Separate features and target
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    # Stratified train/test split to preserve the conversion rate ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    print(f"\nTraining set: {len(X_train)} accounts ({y_train.mean():.1%} conversion rate)")
    print(f"Test set:     {len(X_test)} accounts ({y_test.mean():.1%} conversion rate)")

    # Build and train the pipeline
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # --- Evaluation ---
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*50}")
    print(f"MODEL EVALUATION")
    print(f"{'='*50}")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"AUC-ROC:   {auc:.3f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Convert", "Converted"]))

    # --- Feature importance (logistic regression coefficients) ---
    # Extract feature names after preprocessing
    cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_feature_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = NUMERIC_FEATURES + cat_feature_names

    coefficients = pipeline.named_steps["classifier"].coef_[0]
    feature_importance = pd.DataFrame({
        "feature": all_feature_names,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients),
    }).sort_values("abs_coefficient", ascending=False)

    print(f"\nTop 10 Feature Importances:")
    for _, row in feature_importance.head(10).iterrows():
        direction = "+" if row["coefficient"] > 0 else "-"
        print(f"  {direction} {row['feature']:35s} {row['coefficient']:+.4f}")

    # --- Save the trained pipeline ---
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    return pipeline


def assign_tier(probability: float) -> str:
    """
    Assign an account tier (A/B/C/D) based on conversion probability.

    Tier thresholds are calibrated to create a pyramid distribution:
        A (top ~15%):  >= 0.60 probability
        B (next ~25%): >= 0.40 probability
        C (next ~30%): >= 0.20 probability
        D (bottom ~30%): < 0.20 probability
    """
    if probability >= 0.60:
        return "A"
    elif probability >= 0.40:
        return "B"
    elif probability >= 0.20:
        return "C"
    else:
        return "D"


# ---------------------------------------------------------------------------
# Run as a standalone script to train and save the model
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train_and_evaluate()
