
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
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

DATA_PATH = "dataset/processed/features/ipl_training_dataset.parquet"
MODEL_PATH = "models/ipl_chronological_model.pkl"

FEATURES = [
    "team_1",
    "team_2",
    "toss_winner",
    "toss_decision",
    "season",
    "venue",
    "city",
    "match_type"
]


def load_data():

    print("Loading IPL dataset...")

    df = pd.read_parquet(DATA_PATH)
    df = df[FEATURES + ["winner"]].copy()

    # Normalize missing values
    for col in FEATURES + ["winner"]:
        df[col] = df[col].astype(object)
        df[col] = df[col].where(pd.notna(df[col]), np.nan)

    df = df.dropna(subset=["team_1", "team_2", "winner", "season"])

    # Keep matches with a winner among the two teams
    valid = (
        (df["winner"] == df["team_1"]) |
        (df["winner"] == df["team_2"])
    )

    df = df.loc[valid].copy()

    df["team_1_wins"] = (
        df["winner"] == df["team_1"]
    ).astype(int)

    # Extract season year for chronological ordering
    df["season_year"] = (
        df["season"]
        .astype(str)
        .str.extract(r"(\d{4})", expand=False)
    )

    df["season_year"] = pd.to_numeric(
        df["season_year"],
        errors="coerce"
    )

    df = df.dropna(subset=["season_year"])
    df["season_year"] = df["season_year"].astype(int)

    for col in FEATURES:
        df[col] = df[col].apply(
            lambda x: str(x) if pd.notna(x) else np.nan
        )

    return df


def build_model():

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, FEATURES)
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=400,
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

    seasons = sorted(df["season_year"].unique())

    # Reserve the latest 20% of seasons for testing
    test_season_count = max(1, int(np.ceil(len(seasons) * 0.20)))
    test_seasons = seasons[-test_season_count:]

    train_df = df[
        ~df["season_year"].isin(test_seasons)
    ].copy()

    test_df = df[
        df["season_year"].isin(test_seasons)
    ].copy()

    print("\nChronological split")
    print("Training seasons:", sorted(train_df["season_year"].unique()))
    print("Testing seasons:", sorted(test_seasons))
    print("Training matches:", len(train_df))
    print("Testing matches:", len(test_df))

    X_train = train_df[FEATURES]
    y_train = train_df["team_1_wins"]

    X_test = test_df[FEATURES]
    y_test = test_df["team_1_wins"]

    # Verify both target classes exist in both datasets
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError(
            "Both training and testing datasets must contain "
            "Team 1 wins and Team 2 wins."
        )

    model = build_model()

    print("\nTraining on historical seasons...")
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
    print("WICKET-IQ — CHRONOLOGICAL EVALUATION")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Team 2 wins", "Team 1 wins"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nChronological model saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
