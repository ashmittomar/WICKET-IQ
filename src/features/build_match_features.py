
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
# BUILD MATCH FEATURES
# ==================================================

def build_match_features(competition):

    print(f"\nProcessing {competition.upper()}...")

    file_path = INPUT_DIR / f"{competition}_deliveries.parquet"

    columns = [
        "match_id",
        "competition",
        "innings",
        "batting_team",
        "total_runs",
        "batter_runs",
        "total_extras",
        "wides",
        "no_balls",
        "is_wicket",
        "wicket_count",
    ]

    df = pd.read_parquet(file_path, columns=columns)

    numeric_columns = [
        "innings",
        "total_runs",
        "batter_runs",
        "total_extras",
        "wides",
        "no_balls",
        "wicket_count",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)

    df["is_wicket"] = df["is_wicket"].fillna(False).astype(bool)

    # Legal balls
    df["is_legal_delivery"] = (
        (df["wides"] == 0) &
        (df["no_balls"] == 0)
    )

    # --------------------------------------------------
    # INNINGS AGGREGATION
    # --------------------------------------------------

    innings_features = (
        df.groupby(
            ["match_id", "competition", "innings", "batting_team"]
        )
        .agg(
            total_runs=("total_runs", "sum"),
            batter_runs=("batter_runs", "sum"),
            total_extras=("total_extras", "sum"),
            recorded_deliveries=("total_runs", "size"),
            legal_balls=("is_legal_delivery", "sum"),
            recorded_wickets=("wicket_count", "sum"),
        )
        .reset_index()
    )

    innings_features["run_rate"] = (
        innings_features["total_runs"] /
        (innings_features["legal_balls"].replace(0, np.nan) / 6)
    )

    # --------------------------------------------------
    # MATCH-LEVEL AGGREGATION
    # --------------------------------------------------

    match_records = []

    for match_id, match_df in innings_features.groupby("match_id"):

        match_df = match_df.sort_values("innings")

        record = {
            "match_id": match_id,
            "competition": competition.upper(),
            "innings_count": len(match_df),
        }

        # Extract first four innings where available
        for innings_number in range(1, 5):

            innings = match_df[
                match_df["innings"] == innings_number
            ]

            prefix = f"innings_{innings_number}"

            if len(innings) > 0:

                row = innings.iloc[0]

                record[f"{prefix}_team"] = row["batting_team"]
                record[f"{prefix}_runs"] = int(row["total_runs"])
                record[f"{prefix}_wickets"] = int(row["recorded_wickets"])
                record[f"{prefix}_legal_balls"] = int(row["legal_balls"])
                record[f"{prefix}_run_rate"] = row["run_rate"]

            else:

                record[f"{prefix}_team"] = None
                record[f"{prefix}_runs"] = np.nan
                record[f"{prefix}_wickets"] = np.nan
                record[f"{prefix}_legal_balls"] = np.nan
                record[f"{prefix}_run_rate"] = np.nan

        # Target and second-innings result context
        if pd.notna(record["innings_1_runs"]):
            record["target"] = record["innings_1_runs"] + 1
        else:
            record["target"] = np.nan

        if (
            pd.notna(record["innings_1_runs"]) and
            pd.notna(record["innings_2_runs"])
        ):
            record["runs_difference"] = (
                record["innings_2_runs"] -
                record["innings_1_runs"]
            )
        else:
            record["runs_difference"] = np.nan

        match_records.append(record)

    result = pd.DataFrame(match_records)

    print("Matches:", len(result))
    print("Columns:", len(result.columns))

    return result


# ==================================================
# MAIN
# ==================================================

def main():

    all_matches = []

    for competition in COMPETITIONS:

        features = build_match_features(competition)

        if features.empty:
            raise ValueError(
                f"No match features generated for {competition}"
            )

        all_matches.append(features)

    final_features = pd.concat(
        all_matches,
        ignore_index=True
    )

    output_file = OUTPUT_DIR / "match_features.parquet"

    final_features.to_parquet(
        output_file,
        index=False
    )

    print("\n" + "=" * 65)
    print("MATCH FEATURE ENGINEERING COMPLETED")
    print("=" * 65)

    print("Total matches:", len(final_features))
    print("\nCompetition summary:")

    print(
        final_features.groupby("competition")
        .agg(
            matches=("match_id", "count"),
            average_first_innings_score=("innings_1_runs", "mean"),
            average_second_innings_score=("innings_2_runs", "mean"),
        )
        .round(2)
        .to_string()
    )

    print("\nSample records:")
    print(final_features.head(5).to_string(index=False))

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
