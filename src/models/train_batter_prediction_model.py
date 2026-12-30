
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


DATA_PATH = Path(
    "dataset/processed/features/ipl_batter_prediction.parquet"
)

MODEL_PATH = Path(
    "models/ipl_batter_prediction_model.pkl"
)

REPORT_PATH = Path(
    "reports/batter_prediction_metrics.csv"
)


def main():

    print("=" * 65)
    print("WICKET-IQ — BATTER RUNS PREDICTION")
    print("=" * 65)

    print("\nXGBoost version:", xgb.__version__)

    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    print("\nLoading batter prediction dataset...")

    df = pd.read_parquet(DATA_PATH)

    print("Dataset shape:", df.shape)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["match_date", "runs_scored"]
    ).copy()

    # Extract season year for chronological splitting.
    df["season_year"] = pd.to_numeric(
        df["season"].astype(str).str.extract(
            r"(\d{4})",
            expand=False
        ),
        errors="coerce"
    )

    df = df.dropna(
        subset=["season_year"]
    ).copy()

    df["season_year"] = df["season_year"].astype(int)

    # --------------------------------------------------
    # 2. DEFINE FEATURES AND TARGET
    # --------------------------------------------------

    categorical_features = [
        "season",
        "venue",
        "city",
        "batting_team",
        "opponent",
        "batter",
        "innings",
    ]

    numeric_features = [
        "previous_innings",
        "previous_matches",
        "historical_runs",
        "historical_balls",
        "historical_average",
        "historical_strike_rate",
        "recent5_average",
        "recent5_strike_rate",
        "recent5_innings",
    ]

    features = categorical_features + numeric_features

    target = "runs_scored"

    X = df[features].copy()
    y = df[target].astype(float)

    # Convert categoricals to strings.
    for col in categorical_features:

        X[col] = X[col].astype("string")

    # --------------------------------------------------
    # 3. CHRONOLOGICAL TRAIN/TEST SPLIT
    # --------------------------------------------------

    seasons = sorted(
        df["season_year"].unique()
    )

    test_count = max(
        1,
        int(np.ceil(len(seasons) * 0.20))
    )

    test_seasons = seasons[-test_count:]

    train_mask = ~df["season_year"].isin(test_seasons)
    test_mask = df["season_year"].isin(test_seasons)

    X_train = X.loc[train_mask].copy()
    X_test = X.loc[test_mask].copy()

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    print("\nTraining seasons:", seasons[:-test_count])
    print("Testing seasons:", test_seasons)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    if X_train.empty or X_test.empty:
        raise ValueError(
            "Chronological split produced an empty dataset."
        )

    # --------------------------------------------------
    # 4. PREPROCESSING
    # --------------------------------------------------

    print("\nPreprocessing features...")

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
            ),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            ),
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
        ]
    )

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print(
        "Processed training shape:",
        X_train_processed.shape
    )

    print(
        "Processed testing shape:",
        X_test_processed.shape
    )

    # --------------------------------------------------
    # 5. TRAIN XGBOOST REGRESSOR
    # --------------------------------------------------

    model = xgb.XGBRegressor(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        device="cuda",
        random_state=42,
        n_jobs=-1,
    )

    training_device = "GPU (CUDA)"

    print("\nAttempting GPU training...")

    try:

        model.fit(
            X_train_processed,
            y_train,
            verbose=False
        )

    except Exception as error:

        print("\nGPU training failed:")
        print(error)

        print("\nRetrying with CPU...")

        model = xgb.XGBRegressor(
            n_estimators=600,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=3,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            device="cpu",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(
            X_train_processed,
            y_train,
            verbose=False
        )

        training_device = "CPU"

    # --------------------------------------------------
    # 6. PREDICTIONS
    # --------------------------------------------------

    predictions = model.predict(
        X_test_processed
    )

    # --------------------------------------------------
    # 7. EVALUATION
    # --------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 65)
    print("BATTER RUNS PREDICTION RESULTS")
    print("=" * 65)

    print("Training device:", training_device)
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print(f"\nMAE: {mae:.2f} runs")
    print(f"RMSE: {rmse:.2f} runs")
    print(f"R2 Score: {r2:.4f}")

    # --------------------------------------------------
    # 8. INNINGS-WISE EVALUATION
    # --------------------------------------------------

    print("\nInnings-wise evaluation:")

    test_results = df.loc[
        test_mask,
        ["innings"]
    ].copy()

    test_results["actual_runs"] = y_test.to_numpy()
    test_results["predicted_runs"] = predictions

    for innings, group in test_results.groupby("innings"):

        innings_mae = mean_absolute_error(
            group["actual_runs"],
            group["predicted_runs"]
        )

        innings_rmse = np.sqrt(
            mean_squared_error(
                group["actual_runs"],
                group["predicted_runs"]
            )
        )

        print(
            f"Innings {innings} | "
            f"Records: {len(group)} | "
            f"MAE: {innings_mae:.2f} | "
            f"RMSE: {innings_rmse:.2f}"
        )

    # --------------------------------------------------
    # 9. SAVE MODEL
    # --------------------------------------------------

    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": features,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "training_device": training_device,
        "test_seasons": test_seasons,
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2),
        },
    }

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        artifact,
        MODEL_PATH
    )

    print("\nModel saved:", MODEL_PATH)

    # --------------------------------------------------
    # 10. SAVE EVALUATION REPORT
    # --------------------------------------------------

    report = pd.DataFrame([
        {
            "model": "XGBoost Batter Runs",
            "training_device": training_device,
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }
    ])

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        REPORT_PATH,
        index=False
    )

    print("Report saved:", REPORT_PATH)

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
