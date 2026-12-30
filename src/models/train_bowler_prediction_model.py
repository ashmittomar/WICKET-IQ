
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
    "dataset/processed/features/ipl_bowler_prediction.parquet"
)

MODEL_PATH = Path(
    "models/ipl_bowler_prediction_model.pkl"
)

REPORT_PATH = Path(
    "reports/bowler_prediction_metrics.csv"
)


def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    }


def main():

    print("=" * 65)
    print("WICKET-IQ — BOWLER WICKET PREDICTION")
    print("=" * 65)

    print("\nXGBoost version:", xgb.__version__)

    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    print("\nLoading bowler prediction dataset...")

    df = pd.read_parquet(DATA_PATH)

    print("Dataset shape:", df.shape)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["match_date", "wickets_taken"]
    ).copy()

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
    # 2. FEATURES AND TARGET
    # --------------------------------------------------

    categorical_features = [
        "season",
        "venue",
        "city",
        "batting_team",
        "opponent",
        "bowler",
        "innings",
    ]

    numeric_features = [
        "previous_innings",
        "previous_matches",
        "historical_wickets",
        "historical_runs_conceded",
        "historical_balls",
        "historical_economy",
        "historical_average",
        "historical_strike_rate",
        "recent5_wickets",
        "recent5_economy",
    ]

    features = (
        categorical_features + numeric_features
    )

    target = "wickets_taken"

    X = df[features].copy()
    y = df[target].astype(float)

    for col in categorical_features:
        X[col] = X[col].astype("string")

    # --------------------------------------------------
    # 3. CHRONOLOGICAL SPLIT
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
    # 7. BASELINE COMPARISON
    # --------------------------------------------------

    # Baseline predicts the training-set mean wickets
    # for every bowler innings in the test set.
    baseline_value = float(y_train.mean())

    baseline_predictions = np.full(
        len(y_test),
        baseline_value
    )

    xgb_metrics = calculate_metrics(
        y_test,
        predictions
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    print("\n" + "=" * 65)
    print("BOWLER WICKET PREDICTION RESULTS")
    print("=" * 65)

    print("Training device:", training_device)
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nXGBoost:")

    print(
        f"MAE: {xgb_metrics['MAE']:.4f} wickets"
    )

    print(
        f"RMSE: {xgb_metrics['RMSE']:.4f} wickets"
    )

    print(
        f"R2 Score: {xgb_metrics['R2']:.4f}"
    )

    print("\nTraining mean baseline:")

    print(
        f"MAE: {baseline_metrics['MAE']:.4f} wickets"
    )

    print(
        f"RMSE: {baseline_metrics['RMSE']:.4f} wickets"
    )

    print(
        f"R2 Score: {baseline_metrics['R2']:.4f}"
    )

    # --------------------------------------------------
    # 8. INNINGS-WISE EVALUATION
    # --------------------------------------------------

    print("\nInnings-wise evaluation:")

    test_results = df.loc[
        test_mask,
        ["innings"]
    ].copy()

    test_results["actual_wickets"] = y_test.to_numpy()

    test_results["predicted_wickets"] = predictions

    for innings, group in test_results.groupby("innings"):

        innings_mae = mean_absolute_error(
            group["actual_wickets"],
            group["predicted_wickets"]
        )

        innings_rmse = np.sqrt(
            mean_squared_error(
                group["actual_wickets"],
                group["predicted_wickets"]
            )
        )

        print(
            f"Innings {innings} | "
            f"Records: {len(group)} | "
            f"MAE: {innings_mae:.4f} | "
            f"RMSE: {innings_rmse:.4f}"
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
        "baseline_value": baseline_value,
        "metrics": {
            "mae": float(xgb_metrics["MAE"]),
            "rmse": float(xgb_metrics["RMSE"]),
            "r2": float(xgb_metrics["R2"]),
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
    # 10. SAVE REPORT
    # --------------------------------------------------

    report = pd.DataFrame([
        {
            "model": "XGBoost Bowler Wickets",
            "training_device": training_device,
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "MAE": xgb_metrics["MAE"],
            "RMSE": xgb_metrics["RMSE"],
            "R2": xgb_metrics["R2"],
        },
        {
            "model": "Training Mean Baseline",
            "training_device": "CPU",
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "MAE": baseline_metrics["MAE"],
            "RMSE": baseline_metrics["RMSE"],
            "R2": baseline_metrics["R2"],
        },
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
