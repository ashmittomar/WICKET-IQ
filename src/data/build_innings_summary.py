
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


DATA_DIR = Path("dataset/processed/deliveries")
OUTPUT_DIR = Path("dataset/processed")

COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

BATCH_SIZE = 50000

REQUIRED_COLUMNS = [
    "match_id",
    "competition",
    "innings",
    "batting_team",
    "over_number",
    "delivery_number",
    "batter_runs",
    "total_extras",
    "total_runs",
    "wicket_count",
]


def parse_delivery_number(value):
    """Extract the ball number from over.ball notation."""
    try:
        return int(str(value).split(".", 1)[1])
    except (ValueError, IndexError, AttributeError):
        return None


def build_innings_summary():

    print("\nBUILDING INNINGS SUMMARY")
    print("=" * 75)

    all_innings = []

    for competition in COMPETITIONS:

        file_path = DATA_DIR / f"{competition}_deliveries.parquet"

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        print(f"\nProcessing {competition.upper()}...")

        parquet_file = pq.ParquetFile(file_path)

        # Store aggregate values for each innings.
        innings_data = {}

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=REQUIRED_COLUMNS,
        ):

            df = batch.to_pandas()

            grouped = df.groupby(
                [
                    "match_id",
                    "competition",
                    "innings",
                    "batting_team",
                ],
                dropna=False,
            ).agg(
                total_runs=("total_runs", "sum"),
                batter_runs=("batter_runs", "sum"),
                total_extras=("total_extras", "sum"),
                total_wickets=("wicket_count", "sum"),
                delivery_count=("delivery_number", "count"),
                first_over=("over_number", "min"),
                last_over=("over_number", "max"),
            ).reset_index()

            for row in grouped.itertuples(index=False):

                key = (
                    str(row.match_id),
                    row.competition,
                    row.innings,
                    row.batting_team,
                )

                if key not in innings_data:

                    innings_data[key] = {
                        "match_id": str(row.match_id),
                        "competition": row.competition,
                        "innings": row.innings,
                        "batting_team": row.batting_team,
                        "total_runs": 0,
                        "batter_runs": 0,
                        "total_extras": 0,
                        "total_wickets": 0,
                        "delivery_count": 0,
                        "first_over": row.first_over,
                        "last_over": row.last_over,
                    }

                record = innings_data[key]

                record["total_runs"] += int(row.total_runs)
                record["batter_runs"] += int(row.batter_runs)
                record["total_extras"] += int(row.total_extras)
                record["total_wickets"] += int(row.total_wickets)
                record["delivery_count"] += int(row.delivery_count)

                record["first_over"] = min(
                    record["first_over"],
                    row.first_over,
                )

                record["last_over"] = max(
                    record["last_over"],
                    row.last_over,
                )

        # Build one DataFrame per competition.
        competition_df = pd.DataFrame(
            list(innings_data.values())
        )

        # Verify the innings run calculation.
        competition_df["run_check"] = (
            competition_df["batter_runs"]
            + competition_df["total_extras"]
            == competition_df["total_runs"]
        )

        # Calculate overs from recorded legal deliveries.
        # This is only a recorded-delivery proxy, not official overs.
        competition_df["recorded_balls"] = (
            competition_df["delivery_count"]
        )

        competition_df["recorded_overs"] = (
            competition_df["recorded_balls"] / 6
        )

        all_innings.append(competition_df)

        print("Matches:", competition_df["match_id"].nunique())
        print("Innings:", len(competition_df))
        print("Total runs:", competition_df["total_runs"].sum())
        print("Total wickets:", competition_df["total_wickets"].sum())

        del innings_data
        del competition_df

    # Combine all competitions.
    final_df = pd.concat(all_innings, ignore_index=True)

    # Sort output for easier analysis.
    final_df = final_df.sort_values(
        ["competition", "match_id", "innings"]
    ).reset_index(drop=True)

    # Save Parquet.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "innings_summary.parquet"

    final_df.to_parquet(
        output_file,
        index=False,
        engine="pyarrow",
    )

    # --------------------------------------------
    # Final summary
    # --------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL INNINGS SUMMARY")
    print("=" * 75)

    print("Total innings:", len(final_df))
    print("Unique matches:", final_df["match_id"].nunique())
    print("Total runs:", final_df["total_runs"].sum())
    print("Total wickets:", final_df["total_wickets"].sum())

    print("\nCompetition-wise innings:")

    print(
        final_df.groupby("competition")["innings"]
        .count()
    )

    print("\nRun validation errors:")

    print(
        (~final_df["run_check"]).sum()
    )

    print("\nAverage innings score:")

    print(
        final_df.groupby("competition")["total_runs"]
        .mean()
        .round(2)
    )

    print("\nMaximum innings score:")

    print(
        final_df.groupby("competition")["total_runs"]
        .max()
    )

    print("\nOutput saved to:")
    print(output_file)

    print("\nBUILD COMPLETED")


if __name__ == "__main__":
    build_innings_summary()
