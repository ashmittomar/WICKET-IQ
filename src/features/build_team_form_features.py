
import json
from collections import defaultdict, deque

import numpy as np
import pandas as pd


TRAINING_PATH = (
    "dataset/processed/features/ipl_training_dataset.parquet"
)

METADATA_PATH = "dataset/processed/match_metadata.jsonl"

OUTPUT_PATH = (
    "dataset/processed/features/ipl_team_form_features.parquet"
)


def load_ipl_metadata():

    print("Loading IPL match metadata...")

    records = []

    with open(METADATA_PATH, "r", encoding="utf-8") as file:

        for line in file:

            outer = json.loads(line)

            if outer.get("competition") != "IPL":
                continue

            metadata_raw = outer.get("metadata_json")

            if not metadata_raw:
                continue

            metadata = (
                json.loads(metadata_raw)
                if isinstance(metadata_raw, str)
                else metadata_raw
            )

            dates = metadata.get("dates", [])

            if not dates:
                continue

            outcome = metadata.get("outcome", {})
            toss = metadata.get("toss", {})

            records.append({
                "match_id": str(metadata.get("match_id")),
                "match_date": dates[0],
                "metadata_team_1": (
                    metadata.get("teams", [None, None])[0]
                ),
                "metadata_team_2": (
                    metadata.get("teams", [None, None])[1]
                ),
                "metadata_winner": outcome.get("winner"),
                "metadata_toss_winner": toss.get("winner"),
                "metadata_venue": metadata.get("venue"),
            })

    result = pd.DataFrame(records)

    result["match_date"] = pd.to_datetime(
        result["match_date"],
        errors="coerce"
    )

    result = result.dropna(subset=["match_date"])

    if result["match_id"].duplicated().any():
        raise ValueError("Duplicate IPL match IDs in metadata.")

    print("Metadata records:", len(result))

    return result


def load_training_data():

    print("Loading IPL training dataset...")

    df = pd.read_parquet(TRAINING_PATH)

    df["match_id"] = df["match_id"].astype(str)

    return df


def prepare_matches():

    df = load_training_data()
    metadata = load_ipl_metadata()

    df = df.merge(
        metadata,
        on="match_id",
        how="left",
        validate="one_to_one"
    )

    df = df.dropna(
        subset=[
            "match_date",
            "team_1",
            "team_2",
            "winner",
            "venue"
        ]
    ).copy()

    # Keep matches where the winner is one of the two teams.
    valid = (
        (df["winner"] == df["team_1"]) |
        (df["winner"] == df["team_2"])
    )

    df = df.loc[valid].copy()

    df = df.sort_values(
        ["match_date", "match_id"]
    ).reset_index(drop=True)

    print("Matches with dates and valid results:", len(df))

    return df


def build_features(df):

    print("\nBuilding historical team-form features...")

    # Historical match results for each team
    team_history = defaultdict(list)

    # Previous five match results
    recent_history = defaultdict(lambda: deque(maxlen=5))

    # Team-specific venue history
    venue_history = defaultdict(list)

    # Head-to-head history, keyed by unordered team pair
    h2h_history = defaultdict(list)

    # Last match date for each team
    last_match_date = {}

    feature_rows = []

    # Process all matches on one date before updating history.
    for match_date, daily_matches in df.groupby(
        "match_date",
        sort=True
    ):

        daily_updates = []

        for _, match in daily_matches.iterrows():

            team_1 = match["team_1"]
            team_2 = match["team_2"]
            winner = match["winner"]
            venue = match["venue"]

            team_1_win = int(winner == team_1)
            team_2_win = int(winner == team_2)

            # Previous five matches
            recent_1 = list(recent_history[team_1])
            recent_2 = list(recent_history[team_2])

            recent_1_win_rate = (
                np.mean(recent_1) if recent_1 else 0.5
            )

            recent_2_win_rate = (
                np.mean(recent_2) if recent_2 else 0.5
            )

            # Overall historical win rate
            history_1 = team_history[team_1]
            history_2 = team_history[team_2]

            overall_1 = (
                np.mean(history_1) if history_1 else 0.5
            )

            overall_2 = (
                np.mean(history_2) if history_2 else 0.5
            )

            # Venue-specific win rate
            venue_1 = venue_history[(team_1, venue)]
            venue_2 = venue_history[(team_2, venue)]

            venue_1_rate = (
                np.mean(venue_1) if venue_1 else 0.5
            )

            venue_2_rate = (
                np.mean(venue_2) if venue_2 else 0.5
            )

            # Head-to-head history
            pair = tuple(sorted([team_1, team_2]))
            previous_h2h = h2h_history[pair]

            if previous_h2h:
                # History is stored from the perspective of pair[0].
                h2h_team_1_rate = (
                    np.mean(previous_h2h)
                    if team_1 == pair[0]
                    else 1 - np.mean(previous_h2h)
                )
            else:
                h2h_team_1_rate = 0.5

            # Rest days
            previous_date_1 = last_match_date.get(team_1)
            previous_date_2 = last_match_date.get(team_2)

            rest_1 = (
                (match_date - previous_date_1).days
                if previous_date_1 is not None
                else np.nan
            )

            rest_2 = (
                (match_date - previous_date_2).days
                if previous_date_2 is not None
                else np.nan
            )

            feature_rows.append({

                "match_id": match["match_id"],
                "match_date": match_date,

                "team_1_recent5_win_rate": recent_1_win_rate,
                "team_2_recent5_win_rate": recent_2_win_rate,

                "team_1_historical_win_rate": overall_1,
                "team_2_historical_win_rate": overall_2,

                "team_1_venue_win_rate": venue_1_rate,
                "team_2_venue_win_rate": venue_2_rate,

                "team_1_rest_days": rest_1,
                "team_2_rest_days": rest_2,

                "team_1_h2h_win_rate": h2h_team_1_rate,

                "team_1_previous_matches": len(history_1),
                "team_2_previous_matches": len(history_2),

                "h2h_previous_matches": len(previous_h2h),

                "team_1_previous_venue_matches": len(venue_1),
                "team_2_previous_venue_matches": len(venue_2),
            })

            # Store updates. Apply after every match on this date
            # has had its pre-match features calculated.
            daily_updates.append((
                team_1,
                team_2,
                winner,
                venue,
                team_1_win,
                team_2_win
            ))

        # Update historical information after the date is complete.
        for (
            team_1,
            team_2,
            winner,
            venue,
            team_1_win,
            team_2_win
        ) in daily_updates:

            team_history[team_1].append(team_1_win)
            team_history[team_2].append(team_2_win)

            recent_history[team_1].append(team_1_win)
            recent_history[team_2].append(team_2_win)

            venue_history[(team_1, venue)].append(team_1_win)
            venue_history[(team_2, venue)].append(team_2_win)

            pair = tuple(sorted([team_1, team_2]))

            # Store the result from the perspective of the first
            # alphabetically sorted team.
            pair_first_team_win = int(winner == pair[0])

            h2h_history[pair].append(pair_first_team_win)

            last_match_date[team_1] = match_date
            last_match_date[team_2] = match_date

    features = pd.DataFrame(feature_rows)

    result = df.merge(
        features,
        on=["match_id", "match_date"],
        how="inner",
        validate="one_to_one"
    )

    return result


def validate_features(df):

    print("\nValidating engineered features...")

    numeric_columns = [
        col for col in df.columns
        if col.endswith("_win_rate")
    ]

    for col in numeric_columns:

        if not df[col].between(0, 1).all():
            raise ValueError(
                f"Invalid win-rate values in {col}"
            )

    if df["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs in output.")

    print("Duplicate match IDs: 0")
    print("Win-rate values outside [0, 1]: 0")
    print("Feature validation passed!")


def main():

    matches = prepare_matches()

    result = build_features(matches)

    validate_features(result)

    result.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 55)
    print("TEAM FORM FEATURE ENGINEERING COMPLETED")
    print("=" * 55)

    print("Output shape:", result.shape)
    print("Output file:", OUTPUT_PATH)

    print("\nNew historical features:")

    new_columns = [
        col for col in result.columns
        if "recent5" in col
        or "historical_win" in col
        or "venue_win" in col
        or "rest_days" in col
        or "h2h" in col
        or "previous_matches" in col
    ]

    print(new_columns)

    print("\nSample:")
    print(
        result[
            [
                "match_date",
                "team_1",
                "team_2",
                "team_1_recent5_win_rate",
                "team_2_recent5_win_rate",
                "team_1_h2h_win_rate",
                "winner"
            ]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
