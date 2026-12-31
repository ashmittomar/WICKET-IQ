
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed" / "features"
MODEL_DIR = ROOT / "models" / "multi_competition"
REPORT_DIR = ROOT / "reports" / "multi_competition"

COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

# ---------------------------------------------------------
# FEATURE CONFIGURATION
# ---------------------------------------------------------

WINNER_CATEGORICAL = [
    "team_1",
    "team_2",
    "toss_winner",
    "toss_decision",
    "season",
    "venue",
    "city",
    "match_type",
]

WINNER_NUMERIC = [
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
    "team_2_previous_venue_matches",
]

INNINGS_CATEGORICAL = [
    "season",
    "venue",
    "city",
    "batting_team",
    "innings",
]

INNINGS_NUMERIC = [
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
    "wickets_remaining",
]

BATTER_CATEGORICAL = [
    "season",
    "venue",
    "city",
    "batting_team",
    "opponent",
    "batter",
    "innings",
]

BATTER_NUMERIC = [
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

BOWLER_CATEGORICAL = [
    "season",
    "venue",
    "city",
    "batting_team",
    "opponent",
    "bowler",
    "innings",
]

BOWLER_NUMERIC = [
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


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def extract_season_year(df):

    if "season" not in df.columns:
        raise ValueError("Missing season column.")

    year = pd.to_numeric(
        df["season"]
        .astype(str)
        .str.extract(r"(\d{4})", expand=False),
        errors="coerce",
    )

    return year


def chronological_split(df):

    df = df.copy()

    df["season_year"] = extract_season_year(df)

    df = df.dropna(subset=["season_year"]).copy()

    df["season_year"] = df["season_year"].astype(int)

    seasons = sorted(df["season_year"].unique())

    if len(seasons) < 2:
        raise ValueError(
            f"Need at least 2 seasons. Found: {len(seasons)}"
        )

    test_count = max(1, int(np.ceil(len(seasons) * 0.20)))

    test_seasons = seasons[-test_count:]

    train_df = df[
        ~df["season_year"].isin(test_seasons)
    ].copy()

    test_df = df[
        df["season_year"].isin(test_seasons)
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Empty chronological split.")

    return train_df, test_df, test_seasons


def build_preprocessor(categorical, numeric):

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
    ])

    return ColumnTransformer([
        ("categorical", categorical_pipeline, categorical),
        ("numeric", numeric_pipeline, numeric),
    ])


def convert_features(df, categorical, numeric):

    X = df[categorical + numeric].copy()

    for col in categorical:
        X[col] = X[col].astype(object)
        X[col] = X[col].where(X[col].notna(), np.nan)
        X[col] = X[col].apply(
            lambda v: str(v) if pd.notna(v) else np.nan
        )

    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    return X


def train_xgboost(model, X_train, y_train, task_name):

    try:
        print(f"  Attempting GPU training: {task_name}")

        model.set_params(
            tree_method="hist",
            device="cuda",
        )

        model.fit(X_train, y_train, verbose=False)

        return model, "GPU (CUDA)"

    except Exception as error:

        print("  GPU training unavailable.")
        print("  Reason:", str(error)[:300])
        print("  Retrying on CPU...")

        model.set_params(
            tree_method="hist",
            device="cpu",
        )

        model.fit(X_train, y_train, verbose=False)

        return model, "CPU"


def save_artifact(
    model,
    preprocessor,
    features,
    categorical,
    numeric,
    device,
    test_seasons,
    metrics,
    output_path,
):

    artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "features": features,
        "categorical_features": categorical,
        "numeric_features": numeric,
        "training_device": device,
        "test_seasons": list(test_seasons),
        "metrics": metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, output_path)

    print("  Saved:", output_path.relative_to(ROOT))


def available_features(df, categorical, numeric):

    missing = [
        col for col in categorical + numeric
        if col not in df.columns
    ]

    if missing:
        print("  Missing feature columns:", missing)

    categorical = [
        col for col in categorical if col in df.columns
    ]

    numeric = [
        col for col in numeric if col in df.columns
    ]

    if not categorical and not numeric:
        raise ValueError("No usable feature columns found.")

    return categorical, numeric


# ---------------------------------------------------------
# 1. MATCH WINNER
# ---------------------------------------------------------

def train_match_winner(competition):

    print("\n" + "=" * 70)
    print(f"{competition.upper()} — MATCH WINNER")
    print("=" * 70)

    path = DATA_DIR / f"{competition}_training_dataset.parquet"

    df = pd.read_parquet(path)

    required = ["winner", "team_1", "team_2", "season"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=required).copy()

    valid = (
        df["winner"].eq(df["team_1"])
        | df["winner"].eq(df["team_2"])
    )

    df = df.loc[valid].copy()

    # 1 = Team 1 wins, 0 = Team 2 wins
    df["target"] = (
        df["winner"] == df["team_1"]
    ).astype(int)

    train_df, test_df, test_seasons = chronological_split(df)

    categorical, numeric = available_features(
        df,
        WINNER_CATEGORICAL,
        WINNER_NUMERIC,
    )

    X_train = convert_features(train_df, categorical, numeric)
    X_test = convert_features(test_df, categorical, numeric)

    y_train = train_df["target"]
    y_test = test_df["target"]

    if y_train.nunique() < 2:
        raise ValueError("Training data contains only one winner class.")

    print("  Training records:", len(train_df))
    print("  Testing records:", len(test_df))
    print("  Test seasons:", test_seasons)

    preprocessor = build_preprocessor(categorical, numeric)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        device="cuda",
    )

    model, device = train_xgboost(
        model,
        X_train_processed,
        y_train,
        "Match winner",
    )

    predictions = model.predict(X_test_processed)
    probabilities = model.predict_proba(X_test_processed)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    auc = (
        roc_auc_score(y_test, probabilities)
        if y_test.nunique() == 2
        else np.nan
    )

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "roc_auc": float(auc) if pd.notna(auc) else np.nan,
    }

    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Macro F1: {macro_f1:.4f}")
    print(f"  ROC-AUC: {auc:.4f}" if pd.notna(auc) else "  ROC-AUC: N/A")

    output = MODEL_DIR / f"{competition}_match_winner_model.pkl"

    save_artifact(
        model,
        preprocessor,
        categorical + numeric,
        categorical,
        numeric,
        device,
        test_seasons,
        metrics,
        output,
    )

    return {
        "competition": competition.upper(),
        "task": "Match Winner",
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "training_device": device,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "roc_auc": auc,
        "MAE": np.nan,
        "RMSE": np.nan,
        "R2": np.nan,
    }


# ---------------------------------------------------------
# GENERAL REGRESSION TRAINER
# ---------------------------------------------------------

def train_regression(
    competition,
    task_name,
    file_suffix,
    target,
    categorical,
    numeric,
    model_suffix,
):

    print("\n" + "=" * 70)
    print(f"{competition.upper()} — {task_name.upper()}")
    print("=" * 70)

    path = DATA_DIR / f"{competition}_{file_suffix}.parquet"

    df = pd.read_parquet(path)

    required = ["season", target]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df[target] = pd.to_numeric(df[target], errors="coerce")

    df = df.dropna(subset=required).copy()

    categorical, numeric = available_features(
        df,
        categorical,
        numeric,
    )

    train_df, test_df, test_seasons = chronological_split(df)

    X_train = convert_features(train_df, categorical, numeric)
    X_test = convert_features(test_df, categorical, numeric)

    y_train = train_df[target].astype(float)
    y_test = test_df[target].astype(float)

    print("  Training records:", len(train_df))
    print("  Testing records:", len(test_df))
    print("  Test seasons:", test_seasons)

    preprocessor = build_preprocessor(categorical, numeric)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model = xgb.XGBRegressor(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        device="cuda",
    )

    model, device = train_xgboost(
        model,
        X_train_processed,
        y_train,
        task_name,
    )

    predictions = model.predict(X_test_processed)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    # Compare against a simple training-mean baseline.
    baseline = np.full(len(y_test), y_train.mean())

    baseline_mae = mean_absolute_error(y_test, baseline)

    print(f"  MAE: {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2: {r2:.4f}")
    print(f"  Mean baseline MAE: {baseline_mae:.4f}")

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "baseline_mae": float(baseline_mae),
    }

    output = MODEL_DIR / f"{competition}_{model_suffix}_model.pkl"

    save_artifact(
        model,
        preprocessor,
        categorical + numeric,
        categorical,
        numeric,
        device,
        test_seasons,
        metrics,
        output,
    )

    return {
        "competition": competition.upper(),
        "task": task_name,
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "training_device": device,
        "accuracy": np.nan,
        "macro_f1": np.nan,
        "roc_auc": np.nan,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "baseline_MAE": baseline_mae,
    }


# ---------------------------------------------------------
# 2, 3, 4. OTHER PREDICTION TASKS
# ---------------------------------------------------------

def train_innings(competition):

    return train_regression(
        competition=competition,
        task_name="Innings Score",
        file_suffix="innings_prediction",
        target="final_score",
        categorical=INNINGS_CATEGORICAL,
        numeric=INNINGS_NUMERIC,
        model_suffix="innings_score",
    )


def train_batter(competition):

    return train_regression(
        competition=competition,
        task_name="Batter Runs",
        file_suffix="batter_prediction",
        target="runs_scored",
        categorical=BATTER_CATEGORICAL,
        numeric=BATTER_NUMERIC,
        model_suffix="batter_prediction",
    )


def train_bowler(competition):

    return train_regression(
        competition=competition,
        task_name="Bowler Wickets",
        file_suffix="bowler_prediction",
        target="wickets_taken",
        categorical=BOWLER_CATEGORICAL,
        numeric=BOWLER_NUMERIC,
        model_suffix="bowler_prediction",
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("\n" + "=" * 75)
    print("WICKET-IQ — MULTI-COMPETITION MODEL TRAINING")
    print("=" * 75)

    print("XGBoost version:", xgb.__version__)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    failures = []

    for competition in COMPETITIONS:

        print("\n\n" + "#" * 75)
        print(f"PROCESSING {competition.upper()}")
        print("#" * 75)

        tasks = [
            ("Match Winner", train_match_winner),
            ("Innings Score", train_innings),
            ("Batter Runs", train_batter),
            ("Bowler Wickets", train_bowler),
        ]

        for task_name, trainer in tasks:

            try:

                result = trainer(competition)

                results.append(result)

                print(f"\nSUCCESS: {competition.upper()} - {task_name}")

            except Exception as error:

                print(
                    f"\nFAILED: {competition.upper()} - {task_name}"
                )

                print("Reason:", str(error))

                failures.append({
                    "competition": competition.upper(),
                    "task": task_name,
                    "error": str(error),
                })

    # -----------------------------------------------------
    # SAVE COMBINED REPORTS
    # -----------------------------------------------------

    if results:

        report = pd.DataFrame(results)

        report_path = REPORT_DIR / "all_model_metrics.csv"

        report.to_csv(report_path, index=False)

        print("\nCombined metrics saved:", report_path)

        print("\nFINAL MODEL RESULTS")
        print(report.to_string(index=False))

    if failures:

        failure_report = pd.DataFrame(failures)

        failure_path = REPORT_DIR / "training_failures.csv"

        failure_report.to_csv(failure_path, index=False)

        print("\nFailures saved:", failure_path)

        print("\nTRAINING FAILURES")
        print(failure_report.to_string(index=False))

    print("\n" + "=" * 75)
    print("TRAINING SUMMARY")
    print("=" * 75)

    print("Successful models:", len(results))
    print("Failed tasks:", len(failures))
    print("Expected total models:", 16)

    if len(results) == 16:
        print("\nAll 16 models trained successfully.")
    else:
        print("\nSome models need attention. Check the failure report.")

    print("\nModel directory:", MODEL_DIR)
    print("Report directory:", REPORT_DIR)


if __name__ == "__main__":
    main()
