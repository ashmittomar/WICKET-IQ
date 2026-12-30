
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
    confusion_matrix
)


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

DATA_PATH = "dataset/processed/features/ipl_training_dataset.parquet"
MODEL_PATH = "models/ipl_match_winner_model.pkl"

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

TARGET = "winner"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    print("Loading IPL training dataset...")

    df = pd.read_parquet(DATA_PATH)

    print("Dataset shape:", df.shape)

    # Keep only required columns
    df = df[FEATURES + [TARGET]].copy()

    # Convert Pandas missing values to NumPy-compatible NaN
    for col in FEATURES + [TARGET]:
        df[col] = df[col].astype(object)
        df[col] = df[col].where(pd.notna(df[col]), np.nan)

    # Remove rows without target
    df = df.dropna(subset=[TARGET])

    # Convert feature columns to strings, preserving missing values
    for col in FEATURES:
        df[col] = df[col].apply(
            lambda x: str(x) if pd.notna(x) else np.nan
        )

    print("Clean dataset shape:", df.shape)
    print("Winner classes:", df[TARGET].nunique())

    return df


# --------------------------------------------------
# 3. BUILD MODEL
# --------------------------------------------------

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

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model


# --------------------------------------------------
# 4. TRAIN AND EVALUATE
# --------------------------------------------------

def main():

    df = load_data()

    X = df[FEATURES]
    y = df[TARGET]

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

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    print("Training completed!")

    # Predictions
    predictions = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 55)
    print("IPL MATCH WINNER MODEL — BASELINE RESULTS")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    ))

    # Save model
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully:", MODEL_PATH)


if __name__ == "__main__":
    main()
