
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

DATA_PATH = "dataset/processed/features/ipl_training_dataset.parquet"
MODEL_PATH = "models/ipl_binary_winner_model.pkl"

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

    # Convert missing values to np.nan
    for col in FEATURES + ["winner"]:
        df[col] = df[col].astype(object)
        df[col] = df[col].where(pd.notna(df[col]), np.nan)

    # Remove records without essential team/winner information
    df = df.dropna(subset=["team_1", "team_2", "winner"])

    # Keep only matches where winner matches one of the two teams
    valid = (
        (df["winner"] == df["team_1"]) |
        (df["winner"] == df["team_2"])
    )

    excluded = int((~valid).sum())
    df = df.loc[valid].copy()

    # Target: 1 = Team 1 wins, 0 = Team 2 wins
    df["team_1_wins"] = (
        df["winner"] == df["team_1"]
    ).astype(int)

    for col in FEATURES:
        df[col] = df[col].apply(
            lambda x: str(x) if pd.notna(x) else np.nan
        )

    print("Usable matches:", len(df))
    print("Excluded matches:", excluded)
    print("Team 1 wins:", int(df["team_1_wins"].sum()))
    print("Team 2 wins:", int((df["team_1_wins"] == 0).sum()))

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

    X = df[FEATURES]
    y = df["team_1_wins"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    model = build_model()

    print("\nTraining binary Random Forest...")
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
    print("WICKET-IQ — BINARY MATCH WINNER RESULTS")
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

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
