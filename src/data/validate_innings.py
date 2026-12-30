
from pathlib import Path
from collections import defaultdict

import pyarrow.parquet as pq


DATA_DIR = Path("dataset/processed/deliveries")
COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

BATCH_SIZE = 50000

COLUMNS = [
    "match_id",
    "innings",
    "batting_team",
    "over_number",
    "delivery_number",
    "total_runs",
    "wicket_count",
]


def parse_delivery_number(value):
    """Convert over.ball string into an integer tuple."""
    try:
        over, ball = str(value).split(".", 1)
        return int(over), int(ball)
    except (ValueError, AttributeError):
        return None


print("\nCHRONOLOGICAL AND INNINGS-LEVEL VALIDATION")
print("=" * 75)


global_stats = defaultdict(int)
global_innings = 0

for competition in COMPETITIONS:

    file_path = DATA_DIR / f"{competition}_deliveries.parquet"

    if not file_path.exists():
        print(f"Missing file: {file_path}")
        continue

    parquet_file = pq.ParquetFile(file_path)

    # Aggregated statistics for each innings.
    innings_stats = {}

    # Chronological validation state.
    previous_match = None
    previous_innings = None
    previous_over = None
    previous_ball = None

    stats = defaultdict(int)
    issue_samples = []

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=COLUMNS,
    ):

        df = batch.to_pandas()

        for row in df.itertuples(index=False, name=None):

            (
                match_id,
                innings,
                batting_team,
                over_number,
                delivery_number,
                total_runs,
                wicket_count,
            ) = row

            match_id = str(match_id)

            # ---------------------------------------
            # 1. Create or update innings aggregate
            # ---------------------------------------

            innings_key = (match_id, innings)

            if innings_key not in innings_stats:

                innings_stats[innings_key] = {
                    "runs": 0,
                    "wickets": 0,
                    "deliveries": 0,
                    "teams": set(),
                }

            aggregate = innings_stats[innings_key]

            aggregate["runs"] += int(total_runs or 0)
            aggregate["wickets"] += int(wicket_count or 0)
            aggregate["deliveries"] += 1

            if batting_team:
                aggregate["teams"].add(str(batting_team).strip())

            # ---------------------------------------
            # 2. Parse delivery sequence
            # ---------------------------------------

            parsed = parse_delivery_number(delivery_number)

            if parsed is None:
                stats["invalid_delivery_numbers"] += 1
                continue

            delivery_over, delivery_ball = parsed

            # ---------------------------------------
            # 3. Check chronological ordering
            # ---------------------------------------

            if previous_match != match_id or previous_innings != innings:

                previous_match = match_id
                previous_innings = innings
                previous_over = delivery_over
                previous_ball = delivery_ball

            else:

                if delivery_over < previous_over:

                    stats["backward_over_movements"] += 1

                    if len(issue_samples) < 10:
                        issue_samples.append(
                            (
                                match_id,
                                innings,
                                "Over moved backwards",
                                previous_over,
                                delivery_over,
                            )
                        )

                elif delivery_over == previous_over:

                    if delivery_ball <= previous_ball:

                        stats["backward_ball_movements"] += 1

                        if len(issue_samples) < 10:
                            issue_samples.append(
                                (
                                    match_id,
                                    innings,
                                    "Ball sequence did not increase",
                                    previous_ball,
                                    delivery_ball,
                                )
                            )

                previous_over = delivery_over
                previous_ball = delivery_ball

    # -------------------------------------------
    # 4. Validate innings aggregates
    # -------------------------------------------

    for innings_key, aggregate in innings_stats.items():

        stats["total_innings"] += 1

        if aggregate["deliveries"] == 0:
            stats["empty_innings"] += 1

        if aggregate["runs"] < 0:
            stats["negative_innings_runs"] += 1

        if aggregate["wickets"] < 0:
            stats["negative_innings_wickets"] += 1

        if len(aggregate["teams"]) == 0:
            stats["missing_batting_team"] += 1

        if len(aggregate["teams"]) > 1:
            stats["multiple_batting_teams"] += 1

    # -------------------------------------------
    # 5. Competition report
    # -------------------------------------------

    print(f"\nCOMPETITION: {competition.upper()}")
    print("-" * 75)

    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nSample issues:")

    if issue_samples:
        for issue in issue_samples:
            print(issue)
    else:
        print("No chronological ordering issues found.")

    for key, value in stats.items():
        global_stats[key] += value

    global_innings += stats["total_innings"]


# -----------------------------------------------
# 6. Global summary
# -----------------------------------------------

print("\n" + "=" * 75)
print("GLOBAL INNINGS VALIDATION SUMMARY")
print("=" * 75)

print("Total innings:", global_innings)

for key, value in global_stats.items():

    if key != "total_innings":
        print(f"{key}: {value}")


# -----------------------------------------------
# 7. Final status
# -----------------------------------------------

issue_keys = [
    "invalid_delivery_numbers",
    "backward_over_movements",
    "backward_ball_movements",
    "empty_innings",
    "negative_innings_runs",
    "negative_innings_wickets",
    "missing_batting_team",
    "multiple_batting_teams",
]

total_issues = sum(global_stats[key] for key in issue_keys)

print("\n" + "=" * 75)

if total_issues == 0:
    print("RESULT: ALL CHRONOLOGICAL AND INNINGS CHECKS PASSED")
else:
    print("RESULT: ISSUES FOUND - INVESTIGATION REQUIRED")

print("=" * 75)
