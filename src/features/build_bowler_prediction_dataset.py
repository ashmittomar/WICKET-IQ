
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
    "dataset/processed/features/ipl_bowler_prediction.parquet"
)

# Dismissals credited to the bowler.
CREDITED_DISMISSALS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}


# ==========================================================
# 1. LOAD IPL METADATA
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
# 2. OPPONENT
# ==========================================================

def get_opponent(batting_team, teams):

    if not isinstance(teams, list):
        return "Unknown"

    for team in teams:

        if str(team) != str(batting_team):
            return str(team)

    return "Unknown"


# ==========================================================
# 3. BOWLER-CREDITED WICKETS
# ==========================================================

def get_credited_wickets(value):

    if pd.isna(value):
        return 0

    methods = [
        method.strip().casefold()
        for method in str(value).split(",")
        if method.strip()
    ]

    return sum(
        method in CREDITED_DISMISSALS
        for method in methods
    )


# ==========================================================
# 4. MAIN
# ==========================================================

def main():

    print("=" * 65)
    print("WICKET-IQ — BOWLER PREDICTION DATASET")
    print("=" * 65)

    print("\nLoading IPL delivery data...")

    df = pd.read_parquet(DELIVERY_PATH)

    df["match_id"] = df["match_id"].astype(str)

    print("Delivery records:", len(df))

    print("\nLoading match metadata...")

    metadata_map = load_metadata()

    print("IPL metadata records:", len(metadata_map))

    if not metadata_map:
        raise ValueError("No IPL metadata loaded.")

    metadata_df = pd.DataFrame.from_dict(
        metadata_map,
        orient="index"
    )

    metadata_df.index.name = "match_id"
    metadata_df = metadata_df.reset_index()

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
        raise ValueError("Metadata merge returned no deliveries.")

    # Only first and second innings.
    df = df[
        df["innings"].isin([1, 2])
    ].copy()

    df = df.dropna(
        subset=["bowler", "batting_team"]
    ).copy()

    # ------------------------------------------------------
    # Numeric cleaning
    # ------------------------------------------------------

    numeric_columns = [
        "batter_runs",
        "wides",
        "no_balls",
        "byes",
        "leg_byes",
        "penalty_extras",
    ]

    for col in numeric_columns:

        if col not in df.columns:
            df[col] = 0

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    # Legal deliveries: exclude wides and no-balls.
    df["legal_balls"] = (
        (df["wides"] == 0)
        & (df["no_balls"] == 0)
    ).astype(int)

    # Bowler-conceded runs:
    # Batter runs + wides + no-balls.
    # Byes, leg-byes and penalty extras are excluded.
    df["runs_conceded"] = (
        df["batter_runs"]
        + df["wides"]
        + df["no_balls"]
    )

    # Credited wickets only.
    if "dismissal_method" not in df.columns:
        raise ValueError(
            "dismissal_method column not found."
        )

    df["wickets_taken"] = df[
        "dismissal_method"
    ].apply(get_credited_wickets)

    # ------------------------------------------------------
    # Opponent
    # ------------------------------------------------------

    df["opponent"] = df.apply(
        lambda row: get_opponent(
            row["batting_team"],
            row["teams"]
        ),
        axis=1
    )

    df = df.drop(
        columns=["teams"]
    )

    # ------------------------------------------------------
    # Aggregate bowler innings
    # ------------------------------------------------------

    print("\nAggregating bowler innings...")

    group_columns = [
        "match_id",
        "match_date",
        "season",
        "venue",
        "city",
        "innings",
        "batting_team",
        "opponent",
        "bowler",
    ]

    bowler_innings = (
        df.groupby(
            group_columns,
            as_index=False,
            dropna=False
        )
        .agg(
            runs_conceded=(
                "runs_conceded", "sum"
            ),
            legal_balls=(
                "legal_balls", "sum"
            ),
            wickets_taken=(
                "wickets_taken", "sum"
            ),
        )
    )

    print(
        "Bowler innings records:",
        len(bowler_innings)
    )

    if bowler_innings.empty:
        raise ValueError(
            "Bowler innings aggregation returned zero records."
        )

    bowler_innings = bowler_innings.sort_values(
        [
            "match_date",
            "match_id",
            "innings",
            "bowler",
        ]
    ).reset_index(drop=True)

    # ------------------------------------------------------
    # Historical bowler features
    # ------------------------------------------------------

    print("\nBuilding historical bowler features...")

    history = defaultdict(list)

    recent_history = defaultdict(
        lambda: deque(maxlen=5)
    )

    output_rows = []

    for match_date, date_group in bowler_innings.groupby(
        "match_date",
        sort=True
    ):

        date_updates = []

        for _, row in date_group.iterrows():

            bowler = row["bowler"]

            previous = history[bowler]
            recent = recent_history[bowler]

            previous_innings = len(previous)

            previous_runs = sum(
                item["runs"]
                for item in previous
            )

            previous_balls = sum(
                item["balls"]
                for item in previous
            )

            previous_wickets = sum(
                item["wickets"]
                for item in previous
            )

            previous_matches = len({
                item["match_id"]
                for item in previous
            })

            historical_economy = (
                previous_runs * 6 / previous_balls
                if previous_balls > 0 else 0
            )

            historical_average = (
                previous_runs / previous_wickets
                if previous_wickets > 0 else 0
            )

            historical_strike_rate = (
                previous_balls / previous_wickets
                if previous_wickets > 0 else 0
            )

            recent5_wickets = sum(
                item["wickets"]
                for item in recent
            )

            recent5_runs = sum(
                item["runs"]
                for item in recent
            )

            recent5_balls = sum(
                item["balls"]
                for item in recent
            )

            recent5_economy = (
                recent5_runs * 6 / recent5_balls
                if recent5_balls > 0 else 0
            )

            output_rows.append({

                "match_id": row["match_id"],
                "match_date": row["match_date"],
                "season": str(row["season"]),
                "venue": str(row["venue"]),
                "city": str(row["city"]),
                "batting_team": str(row["batting_team"]),
                "opponent": str(row["opponent"]),
                "bowler": str(row["bowler"]),
                "innings": int(row["innings"]),

                "previous_innings": previous_innings,
                "previous_matches": previous_matches,

                "historical_wickets": previous_wickets,
                "historical_runs_conceded": previous_runs,
                "historical_balls": previous_balls,

                "historical_economy": historical_economy,
                "historical_average": historical_average,
                "historical_strike_rate": historical_strike_rate,

                "recent5_wickets": recent5_wickets,
                "recent5_economy": recent5_economy,

                "wickets_taken": int(row["wickets_taken"]),
                "runs_conceded": int(row["runs_conceded"]),
                "legal_balls": int(row["legal_balls"]),
            })

            date_updates.append((
                bowler,
                {
                    "match_id": row["match_id"],
                    "runs": int(row["runs_conceded"]),
                    "balls": int(row["legal_balls"]),
                    "wickets": int(row["wickets_taken"]),
                }
            ))

        # Update history after all matches on this date.
        for bowler, item in date_updates:

            history[bowler].append(item)
            recent_history[bowler].append(item)

    result = pd.DataFrame(output_rows)

    if result.empty:
        raise ValueError(
            "Final bowler prediction dataset is empty."
        )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    print("\nDATASET VALIDATION")
    print("=" * 65)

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
            "bowler",
        ]
    ).sum()

    print(
        "Duplicate bowler innings:",
        duplicate_count
    )

    print(
        "Negative wicket targets:",
        (result["wickets_taken"] < 0).sum()
    )

    print(
        "Negative historical values:",
        (
            (result["historical_wickets"] < 0)
            | (result["historical_runs_conceded"] < 0)
            | (result["historical_balls"] < 0)
        ).sum()
    )

    print("\nWickets per bowler innings:")

    print(
        result["wickets_taken"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nAverage wickets by innings:")

    print(
        result.groupby("innings")["wickets_taken"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    print("\nSample records:")

    print(
        result.head(10).to_string(index=False)
    )

    # ------------------------------------------------------
    # SAVE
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
    print("BOWLER PREDICTION DATASET CREATED")
    print("Output:", OUTPUT_PATH)
    print("Total records:", len(result))
    print("Total columns:", len(result.columns))
    print("=" * 65)


if __name__ == "__main__":
    main()
