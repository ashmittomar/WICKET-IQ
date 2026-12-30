
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


DATA_PATH = (
    "dataset/processed/features/ipl_team_form_features.parquet"
)

MODEL_PATH = "models/ipl_xgboost_model.pkl"

CATEGORICAL = [
    "team_1", "team_2", "toss_winner",
    "toss_decision", "season", "venue",
    "city", "match_type"
]

NUMERIC = [
    "team_1_recent5_win_rate",
    "team_2_recent5_win_rate",
    "team_1_historical_win_rate",
    "team_2_historical_win_rate",
    "team_1_venue_win_rate",
    "team_2_venue_win_rate",
    "team_1_rest_days",
    "team_2_rest_days",
    "team_1_h2h_win_rate",
    "team_1_previous_matches",
    "team_2_previous_matches",
    "h2h_previous_matches",
    "team_1_previous_venue_matches",
    "team_2_previous_venue_matches"
]

FEATURES = CATEGORICAL + NUMERIC


def prepare_data():

    print("Loading team-form dataset...")

    df = pd.read_parquet(DATA_PATH)

    df["match_date"] = pd.to_datetime(df["match_date"])

    df = df.dropna(
        subset=["winner", "team_1", "team_2", "season"]
    ).copy()

    df = df[
        (df["winner"] == df["team_1"]) |
        (df["winner"] == df["team_2"])
    ].copy()

    df["target"] = (
        df["winner"] == df["team_1"]
    ).astype(int)

    for col in CATEGORICAL:
        df[col] = df[col].astype(object)
        df[col] = df[col].where(
            pd.notna(df[col]), np.nan
        )
        df[col] = df[col].apply(
            lambda v: str(v) if pd.notna(v) else np.nan
        )

    for col in NUMERIC:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["season_year"] = pd.to_numeric(
        df["season"].astype(str).str.extract(
            r"(\d{4})", expand=False
        ),
        errors="coerce"
    )

    df = df.dropna(subset=["season_year"]).copy()
    df["season_year"] = df["season_year"].astype(int)

    seasons = sorted(df["season_year"].unique())

    test_count = max(
        1, int(np.ceil(len(seasons) * 0.20))
    )

    test_seasons = seasons[-test_count:]

    train = df[
        ~df["season_year"].isin(test_seasons)
    ].copy()

    test = df[
        df["season_year"].isin(test_seasons)
    ].copy()

    print("Training seasons:", sorted(
        train["season_year"].unique()
    ))
    print("Testing seasons:", sorted(test_seasons))
    print("Training matches:", len(train))
    print("Testing matches:", len(test))

    return train, test


def build_preprocessor():

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    return ColumnTransformer([
        ("cat", categorical_pipeline, CATEGORICAL),
        ("num", numeric_pipeline, NUMERIC)
    ])


def main():

    print("XGBoost version:", xgb.__version__)

    train, test = prepare_data()

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    y_train = train["target"]
    y_test = test["target"]

    preprocessor = build_preprocessor()

    print("\nPreprocessing features...")

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Keep model configuration identical for GPU/CPU comparison.
    common_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1
    }

    print("\nAttempting XGBoost CUDA training...")

    model = xgb.XGBClassifier(
        **common_params,
        tree_method="hist",
        device="cuda"
    )

    actual_device = "GPU (CUDA)"

    try:
        model.fit(
            X_train_processed,
            y_train,
            verbose=False
        )

    except Exception as error:

        print("\nGPU training unavailable.")
        print("Reason:", str(error)[:500])
        print("Retrying with CPU...")

        model = xgb.XGBClassifier(
            **common_params,
            tree_method="hist",
            device="cpu"
        )

        model.fit(
            X_train_processed,
            y_train,
            verbose=False
        )

        actual_device = "CPU"

    predictions = model.predict(X_test_processed)
    probabilities = model.predict_proba(
        X_test_processed
    )[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    print("\n" + "=" * 55)
    print("WICKET-IQ — XGBOOST RESULTS")
    print("=" * 55)

    print("Training device:", actual_device)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Team 2 wins", "Team 1 wins"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    os.makedirs("models", exist_ok=True)

    # Save preprocessing and model together.
    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": FEATURES,
        "categorical_features": CATEGORICAL,
        "numeric_features": NUMERIC,
        "training_device": actual_device
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
