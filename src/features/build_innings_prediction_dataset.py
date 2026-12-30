
import json
import numpy as np
import pandas as pd


DELIVERY_PATH = (
    "dataset/processed/deliveries/ipl_deliveries.parquet"
)

METADATA_PATH = "dataset/processed/match_metadata.jsonl"

OUTPUT_PATH = (
    "dataset/processed/features/ipl_innings_prediction.parquet"
)

SNAPSHOT_BALLS = [36, 60, 90]


def load_metadata():

    records = []

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        for line in file:

            outer = json.loads(line)

            if outer.get("competition") != "IPL":
                continue

            raw = outer.get("metadata_json")

            if not raw:
                continue

            metadata = (
                json.loads(raw)
                if isinstance(raw, str)
                else raw
            )

            dates = metadata.get("dates", [])

            records.append({
                "match_id": str(metadata.get("match_id")),
                "season": str(metadata.get("season", "Unknown")),
                "match_date": dates[0] if dates else None,
                "venue": metadata.get("venue", "Unknown"),
                "city": metadata.get("city", "Unknown")
            })

    df = pd.DataFrame(records)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce"
    )

    return df.drop_duplicates("match_id")


def build_dataset():

    print("Loading IPL delivery data...")

    deliveries = pd.read_parquet(DELIVERY_PATH)

    deliveries["match_id"] = (
        deliveries["match_id"].astype(str)
    )

    print("Delivery records:", len(deliveries))

    metadata = load_metadata()

    deliveries = deliveries.merge(
        metadata,
        on="match_id",
        how="left",
        validate="many_to_one"
    )

    # Only standard first and second innings.
    deliveries["innings"] = pd.to_numeric(
        deliveries["innings"],
        errors="coerce"
    )

    deliveries = deliveries[
        deliveries["innings"].isin([1, 2])
    ].copy()

    # Numeric conversions.
    numeric_columns = [
        "total_runs",
        "batter_runs",
        "total_extras",
        "wides",
        "no_balls",
        "is_wicket",
        "over_number"
    ]

    for col in numeric_columns:
        deliveries[col] = pd.to_numeric(
            deliveries[col],
            errors="coerce"
        ).fillna(0)

    # Legal delivery: wides and no-balls do not count.
    deliveries["legal_ball"] = (
        (deliveries["wides"] == 0) &
        (deliveries["no_balls"] == 0)
    ).astype(int)

    deliveries["four"] = (
        deliveries["batter_runs"] == 4
    ).astype(int)

    deliveries["six"] = (
        deliveries["batter_runs"] == 6
    ).astype(int)

    deliveries["wicket_event"] = (
        deliveries["is_wicket"].astype(int)
    )

    # Preserve original delivery order within each innings.
    # The processing pipeline stores deliveries chronologically.
    group_columns = ["match_id", "innings"]

    output = []

    groups = deliveries.groupby(
        group_columns,
        sort=False
    )

    print("Processing innings:", len(groups))

    for (match_id, innings), group in groups:

        group = group.reset_index(drop=True)

        if group.empty:
            continue

        final_score = int(group["total_runs"].sum())

        if final_score < 0:
            continue

        group["legal_balls_so_far"] = (
            group["legal_ball"].cumsum()
        )

        group["runs_so_far"] = (
            group["total_runs"].cumsum()
        )

        group["batter_runs_so_far"] = (
            group["batter_runs"].cumsum()
        )

        group["extras_so_far"] = (
            group["total_extras"].cumsum()
        )

        group["wickets_so_far"] = (
            group["wicket_event"].cumsum()
        )

        group["fours_so_far"] = (
            group["four"].cumsum()
        )

        group["sixes_so_far"] = (
            group["six"].cumsum()
        )

        group["wides_so_far"] = (
            group["wides"].cumsum()
        )

        group["no_balls_so_far"] = (
            group["no_balls"].cumsum()
        )

        # Generate snapshots after 6, 10 and 15 overs.
        for threshold in SNAPSHOT_BALLS:

            eligible = group[
                group["legal_balls_so_far"] >= threshold
            ]

            if eligible.empty:
                continue

            snapshot = eligible.iloc[0]

            balls = int(snapshot["legal_balls_so_far"])
            runs = int(snapshot["runs_so_far"])

            current_run_rate = (
                runs / (balls / 6)
                if balls > 0 else 0
            )

            output.append({

                "match_id": str(match_id),
                "innings": int(innings),

                "season": str(snapshot["season"]),
                "match_date": snapshot["match_date"],
                "venue": str(snapshot["venue"]),
                "city": str(snapshot["city"]),

                "batting_team": str(
                    snapshot["batting_team"]
                ),

                "snapshot_balls": threshold,

                "legal_balls": balls,
                "runs_so_far": runs,
                "wickets_so_far": int(
                    snapshot["wickets_so_far"]
                ),

                "batter_runs_so_far": int(
                    snapshot["batter_runs_so_far"]
                ),

                "extras_so_far": int(
                    snapshot["extras_so_far"]
                ),

                "fours_so_far": int(
                    snapshot["fours_so_far"]
                ),

                "sixes_so_far": int(
                    snapshot["sixes_so_far"]
                ),

                "wides_so_far": int(
                    snapshot["wides_so_far"]
                ),

                "no_balls_so_far": int(
                    snapshot["no_balls_so_far"]
                ),

                "current_run_rate": current_run_rate,

                "balls_remaining": max(0, 120 - balls),

                "wickets_remaining": max(
                    0,
                    10 - int(snapshot["wickets_so_far"])
                ),

                "final_score": final_score
            })

    result = pd.DataFrame(output)

    return result


def validate_dataset(df):

    print("\nValidating prediction dataset...")

    if df.empty:
        raise ValueError("Prediction dataset is empty.")

    if df.duplicated(
        ["match_id", "innings", "snapshot_balls"]
    ).any():
        raise ValueError("Duplicate prediction snapshots found.")

    if (df["final_score"] < df["runs_so_far"]).any():
        raise ValueError(
            "Final score is lower than snapshot score."
        )

    if (df["wickets_so_far"] > 10).any():
        raise ValueError(
            "More than 10 wickets recorded at a snapshot."
        )

    if not df["snapshot_balls"].isin(
        SNAPSHOT_BALLS
    ).all():
        raise ValueError("Unexpected snapshot threshold.")

    print("Duplicate snapshots: 0")
    print("Invalid final scores: 0")
    print("Invalid wicket snapshots: 0")
    print("Validation passed!")


def main():

    result = build_dataset()

    validate_dataset(result)

    result.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 55)
    print("INNINGS PREDICTION DATASET COMPLETED")
    print("=" * 55)

    print("Dataset shape:", result.shape)

    print("\nSnapshot distribution:")
    print(result["snapshot_balls"].value_counts().sort_index())

    print("\nAverage final score:")
    print(
        result.groupby("snapshot_balls")[
            "final_score"
        ].mean().round(2)
    )

    print("\nSample records:")
    print(
        result[
            [
                "match_id",
                "innings",
                "snapshot_balls",
                "runs_so_far",
                "wickets_so_far",
                "current_run_rate",
                "final_score"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
