
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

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
    "wides",
    "no_balls",
    "is_wicket",
    "wicket_count",
    "dismissal_method",
]

# These are not completed dismissals of a batter.
NON_WICKET_DISMISSALS = {
    "retired hurt",
    "retired not out",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_int(value, default=0):
    """Safely convert a value to an integer."""

    if value is None or pd.isna(value):
        return default

    return int(value)


def safe_text(value):
    """Safely convert a value to text."""

    if value is None or pd.isna(value):
        return ""

    return str(value).strip()


def is_legal_delivery(wides, no_balls):
    """
    Wides and no-balls are not legal deliveries.

    Byes and leg-byes do not make a delivery illegal.
    """

    return safe_int(wides) == 0 and safe_int(no_balls) == 0


def calculate_team_wickets(wicket_count, dismissal_method):
    """
    Estimate team wickets from recorded dismissal information.

    A wicket_count fallback is used if dismissal details are
    unavailable. This is provisional and must be checked against
    source scorecards before treating it as official.
    """

    wicket_count = safe_int(wicket_count)
    dismissal_text = safe_text(dismissal_method).lower()

    if wicket_count <= 0:
        return 0

    if not dismissal_text:
        return wicket_count

    dismissals = [
        item.strip()
        for item in dismissal_text.split(",")
        if item.strip()
    ]

    if not dismissals:
        return wicket_count

    team_wickets = sum(
        1
        for dismissal in dismissals
        if dismissal not in NON_WICKET_DISMISSALS
    )

    return team_wickets


def safe_percentage(numerator, denominator):
    """Calculate a percentage without division-by-zero errors."""

    numerator = pd.to_numeric(numerator, errors="coerce").astype(float)
    denominator = pd.to_numeric(denominator, errors="coerce").astype(float)

    result = (numerator / denominator) * 100

    result = result.where(denominator != 0)

    return result.round(2)


def safe_run_rate(total_runs, legal_balls):
    """Calculate cricket run rate using legal balls."""

    runs = pd.to_numeric(total_runs, errors="coerce").astype(float)
    balls = pd.to_numeric(legal_balls, errors="coerce").astype(float)

    result = runs / (balls / 6)

    result = result.where(balls > 0)

    return result.round(3)


def safe_runs_per_wicket(total_runs, team_wickets):
    """Calculate runs per wicket."""

    runs = pd.to_numeric(total_runs, errors="coerce").astype(float)
    wickets = pd.to_numeric(team_wickets, errors="coerce").astype(float)

    result = runs / wickets

    result = result.where(wickets > 0)

    return result.round(2)


# ============================================================
# MAIN FUNCTION
# ============================================================

def build_advanced_innings_stats():

    print("\nBUILDING ADVANCED INNINGS STATISTICS")
    print("=" * 75)

    all_innings = []

    # --------------------------------------------------------
    # PROCESS EACH COMPETITION
    # --------------------------------------------------------

    for competition in COMPETITIONS:

        file_path = DATA_DIR / f"{competition}_deliveries.parquet"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        print(f"\nProcessing {competition.upper()}...")

        parquet_file = pq.ParquetFile(file_path)

        available_columns = set(parquet_file.schema_arrow.names)

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column not in available_columns
        ]

        if missing_columns:
            raise ValueError(
                f"{competition.upper()} is missing columns: "
                f"{missing_columns}"
            )

        innings_data = {}

        # ----------------------------------------------------
        # READ DATA IN BATCHES
        # ----------------------------------------------------

        for batch in parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=REQUIRED_COLUMNS,
        ):

            df = batch.to_pandas()

            for row in df.itertuples(index=False, name=None):

                (
                    match_id,
                    row_competition,
                    innings,
                    batting_team,
                    over_number,
                    delivery_number,
                    batter_runs,
                    total_extras,
                    total_runs,
                    wides,
                    no_balls,
                    is_wicket,
                    wicket_count,
                    dismissal_method,
                ) = row

                match_id = safe_text(match_id)
                row_competition = safe_text(row_competition)
                batting_team = safe_text(batting_team)

                innings = safe_int(innings)
                over_number = safe_int(over_number)

                batter_runs = safe_int(batter_runs)
                total_extras = safe_int(total_extras)
                total_runs = safe_int(total_runs)

                wides = safe_int(wides)
                no_balls = safe_int(no_balls)
                wicket_count = safe_int(wicket_count)

                # Group all deliveries belonging to one innings.
                key = (
                    match_id,
                    row_competition,
                    innings,
                    batting_team,
                )

                if key not in innings_data:

                    innings_data[key] = {

                        "match_id": match_id,
                        "competition": row_competition,
                        "innings": innings,
                        "batting_team": batting_team,

                        "total_runs": 0,
                        "batter_runs": 0,
                        "total_extras": 0,

                        "recorded_deliveries": 0,
                        "legal_balls": 0,

                        "total_wickets_recorded": 0,
                        "team_wickets": 0,
                        "wicket_fallback_deliveries": 0,

                        "wide_extras": 0,
                        "no_ball_extras": 0,

                        "boundary_4s": 0,
                        "boundary_6s": 0,
                        "boundary_runs": 0,

                        "powerplay_runs": 0,
                        "middle_overs_runs": 0,
                        "death_overs_runs": 0,

                        "first_over": over_number,
                        "last_over": over_number,
                    }

                record = innings_data[key]

                # ------------------------------------------------
                # 1. BASIC INNINGS STATISTICS
                # ------------------------------------------------

                record["total_runs"] += total_runs
                record["batter_runs"] += batter_runs
                record["total_extras"] += total_extras

                record["recorded_deliveries"] += 1

                record["total_wickets_recorded"] += wicket_count

                # ------------------------------------------------
                # 2. LEGAL DELIVERIES
                # ------------------------------------------------

                if is_legal_delivery(wides, no_balls):
                    record["legal_balls"] += 1

                # ------------------------------------------------
                # 3. EXTRAS BREAKDOWN
                # ------------------------------------------------

                record["wide_extras"] += wides
                record["no_ball_extras"] += no_balls

                # ------------------------------------------------
                # 4. TEAM WICKETS
                # ------------------------------------------------

                if wicket_count > 0:

                    calculated_wickets = calculate_team_wickets(
                        wicket_count,
                        dismissal_method,
                    )

                    record["team_wickets"] += calculated_wickets

                    if not safe_text(dismissal_method):
                        record["wicket_fallback_deliveries"] += 1

                # ------------------------------------------------
                # 5. BOUNDARY STATISTICS
                # ------------------------------------------------

                if batter_runs == 4:

                    record["boundary_4s"] += 1
                    record["boundary_runs"] += 4

                elif batter_runs == 6:

                    record["boundary_6s"] += 1
                    record["boundary_runs"] += 6

                # ------------------------------------------------
                # 6. PHASE-WISE RUNS
                # ------------------------------------------------

                if over_number < 6:

                    record["powerplay_runs"] += total_runs

                elif over_number < 15:

                    record["middle_overs_runs"] += total_runs

                else:

                    record["death_overs_runs"] += total_runs

                # ------------------------------------------------
                # 7. OVER RANGE
                # ------------------------------------------------

                record["first_over"] = min(
                    record["first_over"],
                    over_number,
                )

                record["last_over"] = max(
                    record["last_over"],
                    over_number,
                )

        # ----------------------------------------------------
        # CONVERT CURRENT COMPETITION TO DATAFRAME
        # ----------------------------------------------------

        competition_df = pd.DataFrame(
            list(innings_data.values())
        )

        if competition_df.empty:
            raise ValueError(
                f"No innings records found for {competition.upper()}"
            )

        # ----------------------------------------------------
        # 8. DERIVED CRICKET STATISTICS
        # ----------------------------------------------------

        # Cricket notation: completed overs and remaining balls.
        competition_df["overs_completed"] = (
            competition_df["legal_balls"] // 6
        )

        competition_df["balls_in_current_over"] = (
            competition_df["legal_balls"] % 6
        )

        competition_df["overs_faced"] = (
            competition_df["overs_completed"].astype(str)
            + "."
            + competition_df["balls_in_current_over"].astype(str)
        )

        # Run rate based on legal deliveries.
        competition_df["run_rate"] = safe_run_rate(
            competition_df["total_runs"],
            competition_df["legal_balls"],
        )

        # Runs scored per team wicket.
        competition_df["runs_per_wicket"] = safe_runs_per_wicket(
            competition_df["total_runs"],
            competition_df["team_wickets"],
        )

        # Percentage of runs scored through batter boundaries.
        competition_df["boundary_percentage"] = safe_percentage(
            competition_df["boundary_runs"],
            competition_df["total_runs"],
        )

        # Percentage of runs contributed by extras.
        competition_df["extras_percentage"] = safe_percentage(
            competition_df["total_extras"],
            competition_df["total_runs"],
        )

        # Percentage of recorded deliveries that were legal.
        competition_df["legal_delivery_percentage"] = safe_percentage(
            competition_df["legal_balls"],
            competition_df["recorded_deliveries"],
        )

        # Validate run calculations.
        competition_df["run_calculation_valid"] = (
            competition_df["batter_runs"]
            + competition_df["total_extras"]
            == competition_df["total_runs"]
        )

        # ----------------------------------------------------
        # IMPORTANT FIX:
        # ADD THE DATAFRAME TO THE FINAL COLLECTION.
        # ----------------------------------------------------

        all_innings.append(competition_df)

        print(
            f"  Innings processed: {len(competition_df):,}"
        )

        print(
            f"  Deliveries processed: "
            f"{competition_df['recorded_deliveries'].sum():,}"
        )

        print(
            f"  Runs processed: "
            f"{competition_df['total_runs'].sum():,}"
        )

    # ========================================================
    # 9. COMBINE ALL COMPETITIONS
    # ========================================================

    if not all_innings:
        raise ValueError(
            "No competition data was collected. "
            "Cannot create the final dataset."
        )

    final_df = pd.concat(
        all_innings,
        ignore_index=True,
    )

    final_df = final_df.sort_values(
        ["competition", "match_id", "innings"]
    ).reset_index(drop=True)

    # ========================================================
    # 10. FINAL VALIDATION
    # ========================================================

    print("\nRUNNING FINAL VALIDATION...")

    run_errors = int(
        (~final_df["run_calculation_valid"]).sum()
    )

    missing_values = int(
        final_df.isna().sum().sum()
    )

    print("Run calculation errors:", run_errors)
    print("Missing statistic values:", missing_values)

    if run_errors > 0:
        print(
            "WARNING: Some innings have incorrect run calculations."
        )

    # ========================================================
    # 11. SAVE OUTPUT
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR / "advanced_innings_stats.parquet"
    )

    final_df.to_parquet(
        output_file,
        index=False,
        engine="pyarrow",
    )

    # ========================================================
    # 12. FINAL REPORT
    # ========================================================

    print("\n" + "=" * 75)
    print("ADVANCED INNINGS STATISTICS SUMMARY")
    print("=" * 75)

    print("Total innings:", f"{len(final_df):,}")

    print(
        "Unique matches:",
        f"{final_df['match_id'].nunique():,}",
    )

    print(
        "Total runs:",
        f"{final_df['total_runs'].sum():,}",
    )

    print(
        "Total legal balls:",
        f"{final_df['legal_balls'].sum():,}",
    )

    print(
        "Total recorded wickets:",
        f"{final_df['total_wickets_recorded'].sum():,}",
    )

    print(
        "Calculated team wickets (provisional):",
        f"{final_df['team_wickets'].sum():,}",
    )

    print(
        "Deliveries using wicket-count fallback:",
        f"{final_df['wicket_fallback_deliveries'].sum():,}",
    )

    print(
        "Run calculation errors:",
        run_errors,
    )

    print("\nCompetition-wise innings:")

    print(
        final_df.groupby("competition")
        .size()
    )

    print("\nAverage run rate by competition:")

    print(
        final_df.groupby("competition")["run_rate"]
        .mean()
        .round(2)
    )

    print("\nAverage innings score by competition:")

    print(
        final_df.groupby("competition")["total_runs"]
        .mean()
        .round(2)
    )

    print("\nOutput saved to:")
    print(output_file)

    print("\nBUILD COMPLETED SUCCESSFULLY")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    build_advanced_innings_stats()
