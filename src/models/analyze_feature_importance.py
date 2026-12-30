
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score


DATA_PATH = (
    "dataset/processed/features/ipl_team_form_features.parquet"
)

MODEL_PATH = "models/ipl_team_form_model.pkl"

OUTPUT_PATH = "reports/team_form_feature_importance.csv"
CHART_PATH = "reports/team_form_feature_importance.png"


def main():

    print("Loading dataset and trained model...")

    df = pd.read_parquet(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    categorical = [
        "team_1",
        "team_2",
        "toss_winner",
        "toss_decision",
        "season",
        "venue",
        "city",
        "match_type"
    ]

    numeric = [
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

    features = categorical + numeric

    df["match_date"] = pd.to_datetime(df["match_date"])

    df = df.dropna(
        subset=["winner", "team_1", "team_2", "match_date"]
    ).copy()

    df = df[
        (df["winner"] == df["team_1"]) |
        (df["winner"] == df["team_2"])
    ].copy()

    df["team_1_wins"] = (
        df["winner"] == df["team_1"]
    ).astype(int)

    df["season_year"] = pd.to_numeric(
        df["season"].astype(str).str.extract(
            r"(\d{4})", expand=False
        ),
        errors="coerce"
    )

    df = df.dropna(subset=["season_year"]).copy()
    df["season_year"] = df["season_year"].astype(int)

    seasons = sorted(df["season_year"].unique())

    test_count = max(1, int(len(seasons) * 0.20))
    test_seasons = seasons[-test_count:]

    test_df = df[
        df["season_year"].isin(test_seasons)
    ].copy()

    X_test = test_df[features].copy()
    y_test = test_df["team_1_wins"]

    # Match the preprocessing used during training.
    for col in categorical:
        X_test[col] = X_test[col].astype(object)
        X_test[col] = X_test[col].where(
            pd.notna(X_test[col]), float("nan")
        )
        X_test[col] = X_test[col].apply(
            lambda x: str(x) if pd.notna(x) else float("nan")
        )

    print("Test records:", len(X_test))

    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="accuracy",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    importance = pd.DataFrame({
        "feature": features,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance.to_string(index=False))

    importance.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Plot
    plot_data = importance.head(15).sort_values(
        "importance_mean"
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        plot_data["feature"],
        plot_data["importance_mean"]
    )

    plt.xlabel("Mean accuracy decrease after permutation")
    plt.title("WICKET-IQ — Feature Importance")
    plt.tight_layout()

    plt.savefig(
        CHART_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", CHART_PATH)


if __name__ == "__main__":
    main()
