
import json
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd


DELIVERY_PATH = Path(
    "dataset/processed/deliveries/ipl_deliveries.parquet"
)

METADATA_PATH = Path(
    "dataset/processed/match_metadata.jsonl"
)

OUTPUT_PATH = Path(
    "dataset/processed/features/ipl_batter_prediction.parquet"
)


# ==========================================================
# 1. LOAD IPL MATCH METADATA
# ==========================================================

def load_metadata():

    metadata_map = {}

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            competition = str(
                record.get("competition", "")
            ).strip().casefold()

            if competition != "ipl":
                continue

            raw_metadata = record.get(
                "metadata_json", {}
            )

            if isinstance(raw_metadata, str):
                raw_metadata = json.loads(raw_metadata)

            if not isinstance(raw_metadata, dict):
                continue

            match_id = str(
                record.get("match_id", "")
            ).strip()

            if not match_id:
                continue

            dates = raw_metadata.get("dates", [])
            teams = raw_metadata.get("teams", [])

            if isinstance(dates, str):
                dates = [dates]

            if not dates:
                continue

            match_date = pd.to_datetime(
                dates[0],
                errors="coerce"
            )

            if pd.isna(match_date):
                continue

            if not isinstance(teams, list):
                teams = []

            metadata_map[match_id] = {
                "match_date": match_date,
                "teams": teams,
                "season": raw_metadata.get(
                    "season", "Unknown"
                ),
                "venue": raw_metadata.get(
                    "venue", "Unknown"
                ),
                "city": raw_metadata.get(
                    "city", "Unknown"
                ),
            }

    return metadata_map


# ==========================================================
# 2. DETERMINE OPPONENT
# ==========================================================

def get_opponent(batting_team, teams):

    if not isinstance(teams, list):
        return "Unknown"

    for team in teams:

        if str(team) != str(batting_team):
            return str(team)

    return "Unknown"


# ==========================================================
# 3. MAIN DATASET BUILDING
# ==========================================================

def main():

    print("=" * 65)
    print("WICKET-IQ — BATTER PREDICTION DATASET")
    print("=" * 65)

    # ------------------------------------------------------
    # Load delivery data
    # ------------------------------------------------------

    print("\nLoading IPL delivery data...")

    df = pd.read_parquet(DELIVERY_PATH)

    df["match_id"] = df["match_id"].astype(str)

    print("Delivery records:", len(df))

    # ------------------------------------------------------
    # Load metadata
    # ------------------------------------------------------

    print("\nLoading match metadata...")

    metadata_map = load_metadata()

    print("IPL metadata records:", len(metadata_map))

    if not metadata_map:
        raise ValueError(
            "No IPL metadata found. Check metadata file."
        )

    metadata_df = pd.DataFrame.from_dict(
        metadata_map,
        orient="index"
    )

    metadata_df.index.name = "match_id"

    metadata_df = metadata_df.reset_index()

    # ------------------------------------------------------
    # Merge delivery and metadata
    # ------------------------------------------------------

    df = df.merge(
        metadata_df,
        on="match_id",
        how="inner",
        validate="many_to_one"
    )

    print(
        "Deliveries after metadata merge:",
        len(df)
    )

    if df.empty:
        raise ValueError(
            "No records after metadata merge."
        )

    # ------------------------------------------------------
    # Filter innings
    # ------------------------------------------------------

    df = df[
        df["innings"].isin([1, 2])
    ].copy()

    df = df.dropna(
        subset=["batter", "batting_team"]
    ).copy()

    # ------------------------------------------------------
    # Numeric cleaning
    # ------------------------------------------------------

    numeric_columns = [
        "batter_runs",
        "wides",
        "no_balls",
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    # Wides are not counted as balls faced.
    # No-balls are counted as balls faced.
    df["balls_faced"] = (
        df["wides"].eq(0).astype(int)
    )

    df["fours"] = (
        df["batter_runs"].eq(4).astype(int)
    )

    df["sixes"] = (
        df["batter_runs"].eq(6).astype(int)
    )

    # ------------------------------------------------------
    # Determine opponent
    # ------------------------------------------------------

    df["opponent"] = df.apply(
        lambda row: get_opponent(
            row["batting_team"],
            row["teams"]
        ),
        axis=1
    )

    # Remove list-valued metadata before groupby.
    df = df.drop(
        columns=["teams"]
    )

    # ------------------------------------------------------
    # Aggregate batter innings
    # ------------------------------------------------------

    print("\nAggregating batter innings...")

    group_columns = [
        "match_id",
        "match_date",
        "season",
        "venue",
        "city",
        "innings",
        "batting_team",
        "opponent",
        "batter",
    ]

    batter_innings = (
        df.groupby(
            group_columns,
            as_index=False,
            dropna=False
        )
        .agg(
            runs_scored=(
                "batter_runs", "sum"
            ),
            balls_faced=(
                "balls_faced", "sum"
            ),
            fours=(
                "fours", "sum"
            ),
            sixes=(
                "sixes", "sum"
            ),
        )
    )

    print(
        "Batter innings records:",
        len(batter_innings)
    )

    if batter_innings.empty:
        raise ValueError(
            "Batter innings aggregation returned zero records."
        )

    # ------------------------------------------------------
    # Sort chronologically
    # ------------------------------------------------------

    batter_innings = batter_innings.sort_values(
        [
            "match_date",
            "match_id",
            "innings",
            "batter",
        ]
    ).reset_index(drop=True)

    # ------------------------------------------------------
    # Build historical features
    # ------------------------------------------------------

    print("\nBuilding historical batter features...")

    history = defaultdict(list)

    recent_history = defaultdict(
        lambda: deque(maxlen=5)
    )

    output_rows = []

    for match_date, date_group in batter_innings.groupby(
        "match_date",
        sort=True
    ):

        date_updates = []

        for _, row in date_group.iterrows():

            batter = row["batter"]

            previous = history[batter]

            recent = recent_history[batter]

            previous_innings = len(previous)

            previous_runs = sum(
                item["runs"]
                for item in previous
            )

            previous_balls = sum(
                item["balls"]
                for item in previous
            )

            previous_matches = len({
                item["match_id"]
                for item in previous
            })

            recent_runs = sum(
                item["runs"]
                for item in recent
            )

            recent_balls = sum(
                item["balls"]
                for item in recent
            )

            recent_innings = len(recent)

            historical_average = (
                previous_runs / previous_innings
                if previous_innings > 0
                else 0
            )

            historical_strike_rate = (
                previous_runs / previous_balls * 100
                if previous_balls > 0
                else 0
            )

            recent5_average = (
                recent_runs / recent_innings
                if recent_innings > 0
                else 0
            )

            recent5_strike_rate = (
                recent_runs / recent_balls * 100
                if recent_balls > 0
                else 0
            )

            output_rows.append({

                # Match information
                "match_id": row["match_id"],
                "match_date": row["match_date"],
                "season": str(row["season"]),
                "venue": str(row["venue"]),
                "city": str(row["city"]),
                "batting_team": str(row["batting_team"]),
                "opponent": str(row["opponent"]),
                "batter": str(row["batter"]),
                "innings": int(row["innings"]),

                # Historical information
                "previous_innings": previous_innings,
                "previous_matches": previous_matches,

                "historical_runs": previous_runs,
                "historical_balls": previous_balls,

                "historical_average": historical_average,
                "historical_strike_rate": historical_strike_rate,

                "recent5_average": recent5_average,
                "recent5_strike_rate": recent5_strike_rate,
                "recent5_innings": recent_innings,

                # Target and actual performance
                "runs_scored": int(row["runs_scored"]),
                "balls_faced": int(row["balls_faced"]),
                "fours": int(row["fours"]),
                "sixes": int(row["sixes"]),
            })

            # Save current innings for future history.
            date_updates.append((
                batter,
                {
                    "match_id": row["match_id"],
                    "runs": int(row["runs_scored"]),
                    "balls": int(row["balls_faced"]),
                }
            ))

        # Update history only after the whole date.
        for batter, item in date_updates:

            history[batter].append(item)

            recent_history[batter].append(item)

    result = pd.DataFrame(output_rows)

    if result.empty:
        raise ValueError(
            "Final batter dataset is empty."
        )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    print("\nDATASET VALIDATION")
    print("=" * 65)

    expected_columns = [
        "match_id",
        "match_date",
        "season",
        "venue",
        "city",
        "batting_team",
        "opponent",
        "batter",
        "innings",
        "previous_innings",
        "previous_matches",
        "historical_runs",
        "historical_balls",
        "historical_average",
        "historical_strike_rate",
        "recent5_average",
        "recent5_strike_rate",
        "recent5_innings",
        "runs_scored",
        "balls_faced",
        "fours",
        "sixes",
    ]

    missing_columns = [
        col for col in expected_columns
        if col not in result.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    print("Dataset shape:", result.shape)

    print(
        "Missing values:",
        result.isna().sum().sum()
    )

    duplicate_count = result.duplicated(
        [
            "match_id",
            "innings",
            "batting_team",
            "batter",
        ]
    ).sum()

    print(
        "Duplicate batter innings:",
        duplicate_count
    )

    print(
        "Negative target values:",
        (result["runs_scored"] < 0).sum()
    )

    print(
        "Negative historical values:",
        (
            (result["historical_runs"] < 0)
            | (result["historical_balls"] < 0)
            | (result["previous_innings"] < 0)
        ).sum()
    )

    print("\nAverage batter runs by innings:")

    print(
        result.groupby("innings")["runs_scored"]
        .agg(
            ["count", "mean", "median"]
        )
        .round(2)
    )

    print("\nSample records:")

    print(
        result.head(10).to_string(index=False)
    )

    # ------------------------------------------------------
    # SAVE DATASET
    # ------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 65)

    print("BATTER PREDICTION DATASET CREATED SUCCESSFULLY")

    print("Output:", OUTPUT_PATH)

    print("Total records:", len(result))

    print("Total columns:", len(result.columns))

    print("=" * 65)


if __name__ == "__main__":
    main()
