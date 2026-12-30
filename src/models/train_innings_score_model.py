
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
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


DATA_PATH = (
    "dataset/processed/features/ipl_innings_prediction.parquet"
)

MODEL_PATH = "models/ipl_innings_score_model.pkl"

CATEGORICAL = [
    "season",
    "venue",
    "city",
    "batting_team",
    "innings"
]

NUMERIC = [
    "snapshot_balls",
    "legal_balls",
    "runs_so_far",
    "wickets_so_far",
    "batter_runs_so_far",
    "extras_so_far",
    "fours_so_far",
    "sixes_so_far",
    "wides_so_far",
    "no_balls_so_far",
    "current_run_rate",
    "balls_remaining",
    "wickets_remaining"
]

FEATURES = CATEGORICAL + NUMERIC
TARGET = "final_score"


def load_data():

    print("Loading innings prediction dataset...")

    df = pd.read_parquet(DATA_PATH)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["match_date", TARGET]
    ).copy()

    # Ensure correct data types.
    for col in CATEGORICAL:
        df[col] = df[col].astype(object)
        df[col] = df[col].where(
            pd.notna(df[col]), np.nan
        )
        df[col] = df[col].apply(
            lambda value: (
                str(value) if pd.notna(value) else np.nan
            )
        )

    for col in NUMERIC:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(subset=[TARGET])

    # Chronological season split.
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

    print("Training seasons:", sorted(
        train_df["season_year"].unique()
    ))

    print("Testing seasons:", sorted(test_seasons))

    print("Training snapshots:", len(train_df))
    print("Testing snapshots:", len(test_df))

    return train_df, test_df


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
        ("categorical", categorical_pipeline, CATEGORICAL),
        ("numeric", numeric_pipeline, NUMERIC)
    ])


def main():

    print("XGBoost version:", xgb.__version__)

    train_df, test_df = load_data()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    preprocessor = build_preprocessor()

    print("\nPreprocessing features...")

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    params = {
        "n_estimators": 600,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 3,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist"
    }

    print("\nAttempting GPU training...")

    model = xgb.XGBRegressor(
        **params,
        device="cuda"
    )

    training_device = "GPU (CUDA)"

    try:
        model.fit(
            X_train_processed,
            y_train,
            verbose=False
        )

    except Exception as error:

        print("GPU training unavailable.")
        print("Reason:", str(error)[:500])
        print("Retrying on CPU...")

        model = xgb.XGBRegressor(
            **params,
            device="cpu"
        )

        model.fit(
            X_train_processed,
            y_train,
            verbose=False
        )

        training_device = "CPU"

    predictions = model.predict(X_test_processed)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 55)
    print("WICKET-IQ — INNINGS SCORE PREDICTION")
    print("=" * 55)

    print("Training device:", training_device)
    print(f"MAE: {mae:.2f} runs")
    print(f"RMSE: {rmse:.2f} runs")
    print(f"R2 Score: {r2:.4f}")

    # Evaluate each snapshot separately.
    results = test_df[
        ["snapshot_balls", "final_score"]
    ].copy()

    results["predicted_score"] = predictions

    print("\nSnapshot-wise evaluation:")

    for snapshot, group in results.groupby(
        "snapshot_balls"
    ):

        snapshot_mae = mean_absolute_error(
            group["final_score"],
            group["predicted_score"]
        )

        snapshot_rmse = np.sqrt(
            mean_squared_error(
                group["final_score"],
                group["predicted_score"]
            )
        )

        print(
            f"{snapshot // 6} overs | "
            f"Records: {len(group)} | "
            f"MAE: {snapshot_mae:.2f} | "
            f"RMSE: {snapshot_rmse:.2f}"
        )

    os.makedirs("models", exist_ok=True)

    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": FEATURES,
        "categorical_features": CATEGORICAL,
        "numeric_features": NUMERIC,
        "training_device": training_device
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
