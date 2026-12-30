
from pathlib import Path
import csv
import pandas as pd

BALL_COLUMNS = [
    "record_type",
    "innings",
    "delivery_number",
    "batting_team",
    "batter",
    "non_striker",
    "bowler",
    "batter_runs",
    "total_extras",
    "wides",
    "no_balls",
    "byes",
    "leg_byes",
    "penalty_extras",
    "dismissal_method",
    "dismissed_players",
    "actual_delivery",
    "non_boundary",
    "fielder_1",
    "fielder_2",
    "fielder_3",
]


def parse_csv_match(file_path, competition):
    metadata = {}
    deliveries = []
    penalty_runs = []

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if not row:
                continue

            record_type = row[0]

            if record_type == "info":
                key = row[1]
                values = row[2:]

                # Every metadata entry is stored as a list of values.
                # Repeated keys are appended consistently.
                metadata.setdefault(key, []).append(values)

            elif record_type == "ball":
                if len(row) != len(BALL_COLUMNS):
                    raise ValueError(
                        f"Unexpected ball record length in {file_path}: "
                        f"{len(row)} fields"
                    )

                deliveries.append(dict(zip(BALL_COLUMNS, row)))

            elif record_type == "penalty_runs":
                penalty_runs.append(row)

    df = pd.DataFrame(deliveries, columns=BALL_COLUMNS)

    numeric_columns = [
        "innings",
        "batter_runs",
        "total_extras",
        "wides",
        "no_balls",
        "byes",
        "leg_byes",
        "penalty_extras",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    df["match_id"] = Path(file_path).stem
    df["competition"] = competition
    df["total_runs"] = df["batter_runs"] + df["total_extras"]

    return df, metadata, penalty_runs



if __name__ == "__main__":

    test_matches = [
        ("dataset/raw/bbl_csv/1023581.csv", "BBL"),
        ("dataset/raw/t20s_csv/1001349.csv", "T20I"),
        ("dataset/raw/wpl_csv/1358929.csv", "WPL"),
    ]

    for file_path, competition in test_matches:

        print("\n" + "=" * 60)
        print(f"COMPETITION: {competition}")
        print("=" * 60)

        df, metadata, penalty_runs = parse_csv_match(
            file_path, competition
        )

        print("Match ID:", df["match_id"].iloc[0])
        print("Teams:", metadata.get("team", []))
        print("Season:", metadata.get("season", []))
        print("Match Type:", metadata.get("match_type", []))
        print("Deliveries:", len(df))
        print("Total Runs:", df["total_runs"].sum())
        print("Batters:", df["batter"].nunique())
        print("Bowlers:", df["bowler"].nunique())

        wickets = df["dismissal_method"].fillna("").ne("").sum()
        print("Dismissal records:", wickets)

        print("Penalty records:", len(penalty_runs))
