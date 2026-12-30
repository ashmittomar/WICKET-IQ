
import json
from pathlib import Path

import pandas as pd


def parse_json_match(file_path, competition="IPL"):

    # --------------------------------------------------
    # 1. LOAD MATCH JSON
    # --------------------------------------------------

    with open(file_path, "r", encoding="utf-8") as file:
        match_data = json.load(file)

    info = match_data.get("info", {})
    innings_data = match_data.get("innings", [])

    deliveries = []

    # --------------------------------------------------
    # 2. PROCESS INNINGS AND DELIVERIES
    # --------------------------------------------------

    for innings_number, innings in enumerate(innings_data, start=1):

        batting_team = innings.get("team", "")

        for over_data in innings.get("overs", []):

            over_number = over_data.get("over", 0)

            for delivery_index, delivery in enumerate(
                over_data.get("deliveries", []), start=1
            ):

                runs = delivery.get("runs", {})
                extras = delivery.get("extras", {})
                wickets = delivery.get("wickets", [])

                # Extract wicket information
                dismissal_methods = []
                dismissed_players = []
                fielders = []

                for wicket in wickets:

                    dismissal_methods.append(
                        wicket.get("kind", "")
                    )

                    dismissed_players.append(
                        wicket.get("player_out", "")
                    )

                    for fielder_info in wicket.get("fielders", []):

                        fielders.append(
                            fielder_info.get("name", "")
                        )

                # Preserve the original source delivery value
                actual_delivery = delivery.get("actual_delivery")

                # --------------------------------------------------
                # IMPORTANT FIX:
                # Use the delivery's position within the over.
                # Do not use actual_delivery as the unique identifier.
                # --------------------------------------------------

                delivery_number = f"{over_number}.{delivery_index}"

                deliveries.append({

                    "record_type": "ball",
                    "match_id": Path(file_path).stem,
                    "competition": competition,

                    "innings": innings_number,
                    "batting_team": batting_team,

                    "over_number": over_number,
                    "delivery_in_over": delivery_index,
                    "delivery_number": delivery_number,
                    "actual_delivery": actual_delivery,

                    "batter": delivery.get("batter", ""),
                    "non_striker": delivery.get("non_striker", ""),
                    "bowler": delivery.get("bowler", ""),

                    "batter_runs": runs.get("batter", 0),
                    "total_extras": runs.get("extras", 0),
                    "total_runs": runs.get("total", 0),

                    "wides": extras.get("wides", 0),
                    "no_balls": extras.get("noballs", 0),
                    "byes": extras.get("byes", 0),
                    "leg_byes": extras.get("legbyes", 0),
                    "penalty_extras": extras.get("penalty", 0),

                    "dismissal_method": "|".join(
                        dismissal_methods
                    ),

                    "dismissed_players": "|".join(
                        dismissed_players
                    ),

                    "fielder_1": fielders[0] if len(fielders) > 0 else "",
                    "fielder_2": fielders[1] if len(fielders) > 1 else "",
                    "fielder_3": fielders[2] if len(fielders) > 2 else "",

                    "non_boundary": delivery.get("non_boundary", 0),

                    "is_wicket": len(wickets) > 0,
                    "wicket_count": len(wickets),

                })

    # --------------------------------------------------
    # 3. CREATE DATAFRAME
    # --------------------------------------------------

    df = pd.DataFrame(deliveries)

    # --------------------------------------------------
    # 4. CONVERT NUMERIC COLUMNS
    # --------------------------------------------------

    numeric_columns = [
        "innings",
        "over_number",
        "delivery_in_over",
        "batter_runs",
        "total_extras",
        "total_runs",
        "wides",
        "no_balls",
        "byes",
        "leg_byes",
        "penalty_extras",
        "wicket_count",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).fillna(0)

    # --------------------------------------------------
    # 5. EXTRACT MATCH METADATA
    # --------------------------------------------------

    metadata = {

        "match_id": Path(file_path).stem,
        "competition": competition,

        "teams": info.get("teams", []),
        "dates": info.get("dates", []),

        "season": info.get("season"),
        "venue": info.get("venue"),
        "city": info.get("city"),

        "match_type": info.get("match_type"),
        "overs": info.get("overs"),

        "toss": info.get("toss"),
        "outcome": info.get("outcome"),

        "player_of_match": info.get("player_of_match", []),

    }

    return df, metadata


# --------------------------------------------------
# 6. TEST THE PARSER
# --------------------------------------------------

if __name__ == "__main__":

    sample = Path("dataset/raw/ipl_json/1082591.json")

    df, metadata = parse_json_match(sample)

    print("\nMATCH METADATA")
    print("=" * 60)

    for key, value in metadata.items():
        print(f"{key}: {value}")

    print("\nDELIVERY DATA")
    print("=" * 60)

    print(
        df[
            [
                "innings",
                "over_number",
                "delivery_in_over",
                "delivery_number",
                "actual_delivery",
                "batter",
                "bowler",
                "total_runs",
            ]
        ].head(10)
    )

    print("\nSUMMARY")
    print("=" * 60)

    print("Deliveries:", len(df))
    print("Total runs:", df["total_runs"].sum())
    print("Batters:", df["batter"].nunique())
    print("Bowlers:", df["bowler"].nunique())

    print("Dismissal records:", df["is_wicket"].sum())
    print("Total wickets:", df["wicket_count"].sum())

    duplicate_keys = df.duplicated(
        subset=[
            "match_id",
            "innings",
            "over_number",
            "delivery_number",
        ]
    ).sum()

    print("Duplicate delivery keys:", duplicate_keys)
