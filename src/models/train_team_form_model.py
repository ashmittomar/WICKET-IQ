
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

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

MODEL_PATH = "models/ipl_team_form_model.pkl"

CATEGORICAL_FEATURES = [
    "team_1",
    "team_2",
    "toss_winner",
    "toss_decision",
    "season",
    "venue",
    "city",
    "match_type"
]

NUMERIC_FEATURES = [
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

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_data():

    print("Loading team-form dataset...")

    df = pd.read_parquet(DATA_PATH)

    required = ALL_FEATURES + [
        "winner",
        "match_date",
        "team_1",
        "team_2"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["match_date"] = pd.to_datetime(df["match_date"])

    # Keep valid match outcomes.
    df = df.dropna(
        subset=["winner", "team_1", "team_2", "match_date"]
    ).copy()

    valid = (
        (df["winner"] == df["team_1"]) |
        (df["winner"] == df["team_2"])
    )

    df = df.loc[valid].copy()

    # Binary target: 1 = Team 1 wins, 0 = Team 2 wins.
    df["team_1_wins"] = (
        df["winner"] == df["team_1"]
    ).astype(int)

    # Normalize categorical missing values.
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(object)
        df[col] = df[col].where(
            pd.notna(df[col]), np.nan
        )

        df[col] = df[col].apply(
            lambda x: str(x) if pd.notna(x) else np.nan
        )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Extract a chronological season year.
    df["season_year"] = pd.to_numeric(
        df["season"].astype(str).str.extract(
            r"(\d{4})", expand=False
        ),
        errors="coerce"
    )

    df = df.dropna(subset=["season_year"]).copy()
    df["season_year"] = df["season_year"].astype(int)

    print("Dataset shape:", df.shape)
    print("Winner records:", len(df))

    return df


def build_model():

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            )
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )


def main():

    df = load_data()

    # Chronological split: latest 20% of seasons for testing.
    seasons = sorted(df["season_year"].unique())

    test_count = max(
        1,
        int(np.ceil(len(seasons) * 0.20))
    )

    test_seasons = seasons[-test_count:]

    train_df = df[
        ~df["season_year"].isin(test_seasons)
    ].copy()

    test_df = df[
        df["season_year"].isin(test_seasons)
    ].copy()

    print("\nChronological split")
    print("Training seasons:", sorted(
        train_df["season_year"].unique()
    ))
    print("Testing seasons:", sorted(test_seasons))

    print("Training matches:", len(train_df))
    print("Testing matches:", len(test_df))

    X_train = train_df[ALL_FEATURES]
    y_train = train_df["team_1_wins"]

    X_test = test_df[ALL_FEATURES]
    y_test = test_df["team_1_wins"]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError(
            "Both datasets must contain both winner classes."
        )

    model = build_model()

    print("\nTraining team-form Random Forest...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    print("\n" + "=" * 55)
    print("WICKET-IQ — TEAM FORM MODEL RESULTS")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Team 2 wins",
                "Team 1 wins"
            ],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
