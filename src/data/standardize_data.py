
from pathlib import Path

import pandas as pd

from process_csv import parse_csv_match
from process_json import parse_json_match


UNIFIED_COLUMNS = [
    "match_id",
    "competition",
    "innings",
    "batting_team",
    "over_number",
    "delivery_number",
    "actual_delivery",
    "batter",
    "non_striker",
    "bowler",
    "batter_runs",
    "total_extras",
    "total_runs",
    "wides",
    "no_balls",
    "byes",
    "leg_byes",
    "penalty_extras",
    "dismissal_method",
    "dismissed_players",
    "fielder_1",
    "fielder_2",
    "fielder_3",
    "non_boundary",
    "is_wicket",
    "wicket_count",
]


def standardize_csv(df):

    df = df.copy()

    df["over_number"] = pd.to_numeric(
        df["delivery_number"].astype(str).str.split(".").str[0],
        errors="coerce"
    )

    # A CSV dismissal field may contain multiple dismissed players.
    df["wicket_count"] = (
        df["dismissed_players"]
        .fillna("")
        .apply(
            lambda x: len([p for p in x.split(",") if p.strip()])
        )
    )

    df["is_wicket"] = df["wicket_count"] > 0

    return add_missing_columns(df)


def standardize_json(df):

    df = df.copy()

    return add_missing_columns(df)


def add_missing_columns(df):

    defaults = {
        "actual_delivery": "",
        "fielder_1": "",
        "fielder_2": "",
        "fielder_3": "",
        "non_boundary": 0,
        "dismissal_method": "",
        "dismissed_players": "",
        "penalty_extras": 0,
        "wides": 0,
        "no_balls": 0,
        "byes": 0,
        "leg_byes": 0,
        "total_extras": 0,
        "wicket_count": 0,
        "is_wicket": False,
    }

    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    for column in UNIFIED_COLUMNS:
        if column not in df.columns:
            df[column] = None

    
    df = df[UNIFIED_COLUMNS].copy()

    # Columns that must contain numeric values
    numeric_columns = [
        "innings",
        "over_number",
        "batter_runs",
        "total_extras",
        "total_runs",
        "wides",
        "no_balls",
        "byes",
        "leg_byes",
        "penalty_extras",
        "non_boundary",
        "wicket_count",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        ).fillna(0).astype("int64")

    # Use consistent string types for text columns
    string_columns = [
        "match_id",
        "competition",
        "batting_team",
        "delivery_number",
        "actual_delivery",
        "batter",
        "non_striker",
        "bowler",
        "dismissal_method",
        "dismissed_players",
        "fielder_1",
        "fielder_2",
        "fielder_3",
    ]

    for column in string_columns:
        df[column] = df[column].fillna("").astype(str)

    df["is_wicket"] = df["is_wicket"].fillna(False).astype(bool)

    return df



def main():

    test_files = [
        (
            "dataset/raw/bbl_csv/1023581.csv",
            "BBL",
            "csv"
        ),
        (
            "dataset/raw/t20s_csv/1001349.csv",
            "T20I",
            "csv"
        ),
        (
            "dataset/raw/wpl_csv/1358929.csv",
            "WPL",
            "csv"
        ),
        (
            "dataset/raw/ipl_json/1082591.json",
            "IPL",
            "json"
        ),
    ]

    all_deliveries = []

    for file_path, competition, file_type in test_files:

        print(f"\nProcessing {competition}...")

        if file_type == "csv":

            df, metadata, penalty_runs = parse_csv_match(
                file_path, competition
            )

            df = standardize_csv(df)

        else:

            df, metadata = parse_json_match(
                file_path, competition
            )

            df = standardize_json(df)

        all_deliveries.append(df)

        print("Match ID:", Path(file_path).stem)
        print("Deliveries:", len(df))
        print("Columns:", len(df.columns))
        print("Metadata available:", len(metadata))

    combined = pd.concat(
        all_deliveries,
        ignore_index=True
    )

    print("\n" + "=" * 55)
    print("UNIFIED DATASET VALIDATION")
    print("=" * 55)

    print("Total deliveries:", len(combined))
    print("Total columns:", len(combined.columns))

    print("\nDeliveries by competition:")
    print(combined.groupby("competition").size())

    print("\nTotal runs by competition:")
    print(combined.groupby("competition")["total_runs"].sum())

    print("\nMissing values:")
    print(combined.isnull().sum())

    output_path = Path(
        "dataset/processed/test_unified_deliveries.parquet"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_parquet(output_path, index=False)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
