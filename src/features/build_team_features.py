
import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "deliveries"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "features"

COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# BUILD TEAM FEATURES
# ==================================================

def build_team_features(competition):

    print(f"\nProcessing {competition.upper()}...")

    file_path = INPUT_DIR / f"{competition}_deliveries.parquet"

    columns = [
        "match_id",
        "competition",
        "innings",
        "batting_team",
        "batter_runs",
        "total_runs",
        "total_extras",
        "wides",
        "no_balls",
    ]

    df = pd.read_parquet(file_path, columns=columns)

    # ----------------------------------------------
    # DATA CLEANING
    # ----------------------------------------------

    numeric_columns = [
        "innings",
        "batter_runs",
        "total_runs",
        "total_extras",
        "wides",
        "no_balls",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    df["batting_team"] = df["batting_team"].astype("string").str.strip()

    df = df[
        df["match_id"].notna() &
        df["batting_team"].notna() &
        (df["batting_team"] != "")
    ].copy()

    # ----------------------------------------------
    # DELIVERY-LEVEL FEATURES
    # ----------------------------------------------

    df["is_legal_delivery"] = (
        (df["wides"] == 0) &
        (df["no_balls"] == 0)
    )

    df["fours"] = (
        df["batter_runs"] == 4
    ).astype(int)

    df["sixes"] = (
        df["batter_runs"] == 6
    ).astype(int)

    # ----------------------------------------------
    # TEAM AGGREGATION
    # ----------------------------------------------

    grouped = df.groupby(
        ["competition", "batting_team"],
        dropna=False
    )

    team_features = grouped.agg(
        matches_played=("match_id", "nunique"),
        total_runs_scored=("total_runs", "sum"),
        total_batter_runs=("batter_runs", "sum"),
        total_extras=("total_extras", "sum"),
        total_balls_faced=("is_legal_delivery", "sum"),
        fours=("fours", "sum"),
        sixes=("sixes", "sum"),
    ).reset_index()

    # ----------------------------------------------
    # ACTUAL INNINGS COUNT
    # ----------------------------------------------

    innings_counts = (
        df[
            ["competition", "batting_team", "match_id", "innings"]
        ]
        .drop_duplicates()
        .groupby(
            ["competition", "batting_team"]
        )
        .size()
        .reset_index(name="innings_played")
    )

    team_features = team_features.merge(
        innings_counts,
        on=["competition", "batting_team"],
        how="left"
    )

    # ----------------------------------------------
    # DERIVED FEATURES
    # ----------------------------------------------

    team_features["boundary_count"] = (
        team_features["fours"] +
        team_features["sixes"]
    )

    team_features["boundary_runs"] = (
        team_features["fours"] * 4 +
        team_features["sixes"] * 6
    )

    team_features["average_score"] = (
        team_features["total_runs_scored"] /
        team_features["innings_played"].replace(0, np.nan)
    )

    team_features["average_run_rate"] = (
        team_features["total_runs_scored"] /
        (team_features["total_balls_faced"].replace(0, np.nan) / 6)
    )

    team_features["boundary_percentage"] = (
        team_features["boundary_runs"] /
        team_features["total_runs_scored"].replace(0, np.nan) * 100
    )

    team_features["extras_percentage"] = (
        team_features["total_extras"] /
        team_features["total_runs_scored"].replace(0, np.nan) * 100
    )

    # ----------------------------------------------
    # FINAL FORMATTING
    # ----------------------------------------------

    team_features["competition"] = competition.upper()

    team_features = team_features.sort_values(
        by="total_runs_scored",
        ascending=False
    ).reset_index(drop=True)

    print("Teams:", len(team_features))
    print(
        "Matches represented:",
        int(team_features["matches_played"].sum())
    )
    print(
        "Innings represented:",
        int(team_features["innings_played"].sum())
    )
    print(
        "Total runs:",
        int(team_features["total_runs_scored"].sum())
    )

    return team_features


# ==================================================
# MAIN
# ==================================================

def main():

    all_features = []

    for competition in COMPETITIONS:

        features = build_team_features(competition)

        if features is None or features.empty:
            raise ValueError(
                f"Feature generation failed for {competition.upper()}"
            )

        all_features.append(features)

    # ----------------------------------------------
    # COMBINE COMPETITIONS
    # ----------------------------------------------

    final_features = pd.concat(
        all_features,
        ignore_index=True
    )

    output_file = OUTPUT_DIR / "team_features.parquet"

    final_features.to_parquet(
        output_file,
        index=False
    )

    # ----------------------------------------------
    # FINAL REPORT
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("TEAM FEATURE ENGINEERING COMPLETED")
    print("=" * 65)

    print("Total team records:", len(final_features))

    print("\nCompetition-wise summary:")

    summary = final_features.groupby("competition").agg(
        teams=("batting_team", "nunique"),
        matches_represented=("matches_played", "sum"),
        innings=("innings_played", "sum"),
        total_runs=("total_runs_scored", "sum")
    )

    print(summary.to_string())

    print("\nIPL team performance:")

    ipl_teams = final_features[
        final_features["competition"] == "IPL"
    ].sort_values(
        "total_runs_scored",
        ascending=False
    )

    print(
        ipl_teams[
            [
                "batting_team",
                "matches_played",
                "innings_played",
                "total_runs_scored",
                "average_score",
                "average_run_rate",
                "boundary_count",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
