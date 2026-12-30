
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_PATH = (
    "dataset/processed/features/ipl_innings_prediction.parquet"
)

MODEL_PATH = "models/ipl_innings_score_model.pkl"


def main():

    print("Loading dataset and model...")

    df = pd.read_parquet(DATA_PATH)
    artifact = joblib.load(MODEL_PATH)

    preprocessor = artifact["preprocessor"]
    model = artifact["model"]
    features = artifact["features"]

    df["match_date"] = pd.to_datetime(df["match_date"])

    df["season_year"] = pd.to_numeric(
        df["season"].astype(str).str.extract(
            r"(\d{4})", expand=False
        ),
        errors="coerce"
    )

    df = df.dropna(
        subset=["season_year", "final_score"]
    ).copy()

    df["season_year"] = df["season_year"].astype(int)

    seasons = sorted(df["season_year"].unique())

    test_count = max(1, int(np.ceil(len(seasons) * 0.20)))
    test_seasons = seasons[-test_count:]

    test_df = df[
        df["season_year"].isin(test_seasons)
    ].copy()

    X_test = test_df[features].copy()
    y_test = test_df["final_score"]

    # Prepare categorical values exactly as during training.
    for col in artifact["categorical_features"]:
        X_test[col] = X_test[col].astype(object)
        X_test[col] = X_test[col].where(
            pd.notna(X_test[col]), np.nan
        )
        X_test[col] = X_test[col].apply(
            lambda v: str(v) if pd.notna(v) else np.nan
        )

    print("Testing seasons:", test_seasons)
    print("Test records:", len(test_df))

    # XGBoost predictions
    processed = preprocessor.transform(X_test)
    xgb_predictions = model.predict(processed)

    # Simple current run-rate projection
    baseline_predictions = (
        test_df["current_run_rate"].to_numpy() * 20
    )

    results = []

    for name, predictions in [
        ("Current run-rate baseline", baseline_predictions),
        ("XGBoost", xgb_predictions)
    ]:

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    comparison = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print("=" * 60)
    print(comparison.to_string(index=False))

    print("\nSNAPSHOT-WISE MAE")

    test_df = test_df.copy()
    test_df["baseline_prediction"] = baseline_predictions
    test_df["xgb_prediction"] = xgb_predictions

    for snapshot, group in test_df.groupby("snapshot_balls"):

        baseline_mae = mean_absolute_error(
            group["final_score"],
            group["baseline_prediction"]
        )

        xgb_mae = mean_absolute_error(
            group["final_score"],
            group["xgb_prediction"]
        )

        print(
            f"{snapshot // 6} overs | "
            f"Baseline MAE: {baseline_mae:.2f} | "
            f"XGBoost MAE: {xgb_mae:.2f}"
        )

    comparison.to_csv(
        "reports/innings_model_comparison.csv",
        index=False
    )

    print("\nComparison saved:")
    print("reports/innings_model_comparison.csv")


if __name__ == "__main__":
    main()
