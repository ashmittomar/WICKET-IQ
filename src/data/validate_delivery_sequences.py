
from pathlib import Path
from collections import defaultdict

import pyarrow.parquet as pq


DATA_DIR = Path("dataset/processed/deliveries")
COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

BATCH_SIZE = 50000

REQUIRED_COLUMNS = [
    "match_id",
    "competition",
    "innings",
    "batting_team",
    "over_number",
    "delivery_number",
    "actual_delivery",
    "batter_runs",
    "total_extras",
    "total_runs",
    "is_wicket",
    "wicket_count",
]


def parse_delivery_number(value):
    """Parse over.ball notation without treating it as a float."""
    try:
        over, ball = str(value).split(".", 1)
        return int(over), int(ball)
    except (ValueError, AttributeError):
        return None


print("\nFULL DELIVERY SEQUENCE VALIDATION")
print("=" * 75)


global_summary = {
    "deliveries": 0,
    "invalid_innings": 0,
    "invalid_over": 0,
    "invalid_delivery_number": 0,
    "over_number_mismatches": 0,
    "invalid_actual_delivery": 0,
    "negative_runs": 0,
    "run_calculation_errors": 0,
    "invalid_wicket_counts": 0,
    "innings_team_changes": 0,
}

issue_samples = defaultdict(list)


for competition in COMPETITIONS:

    file_path = DATA_DIR / f"{competition}_deliveries.parquet"

    if not file_path.exists():
        print(f"\nMissing file: {file_path}")
        continue

    parquet_file = pq.ParquetFile(file_path)

    stats = {
        "deliveries": 0,
        "invalid_innings": 0,
        "invalid_over": 0,
        "invalid_delivery_number": 0,
        "over_number_mismatches": 0,
        "invalid_actual_delivery": 0,
        "negative_runs": 0,
        "run_calculation_errors": 0,
        "invalid_wicket_counts": 0,
        "innings_team_changes": 0,
    }

    # Preserve innings team assignments across batches.
    innings_teams = {}

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=REQUIRED_COLUMNS,
    ):

        df = batch.to_pandas()

        stats["deliveries"] += len(df)

        # Check individual delivery records.
        for row in df.itertuples(index=False, name=None):

            (
                match_id,
                row_competition,
                innings,
                batting_team,
                over_number,
                delivery_number,
                actual_delivery,
                batter_runs,
                total_extras,
                total_runs,
                is_wicket,
                wicket_count,
            ) = row

            match_id = str(match_id)

            def record_issue(issue, message):
                stats[issue] += 1

                if len(issue_samples[issue]) < 10:
                    issue_samples[issue].append(
                        (competition.upper(), match_id, message)
                    )

            # 1. Innings validation.
            if innings is None or innings <= 0:
                record_issue(
                    "invalid_innings",
                    f"Invalid innings: {innings}",
                )

            # 2. Over number validation.
            if over_number is None or over_number < 0:
                record_issue(
                    "invalid_over",
                    f"Invalid over number: {over_number}",
                )

            # 3. Delivery number validation.
            parsed_delivery = parse_delivery_number(delivery_number)

            if parsed_delivery is None:
                record_issue(
                    "invalid_delivery_number",
                    f"Invalid delivery number: {delivery_number}",
                )

            elif over_number is not None:
                delivery_over, delivery_ball = parsed_delivery

                if delivery_over != over_number:
                    record_issue(
                        "over_number_mismatches",
                        (
                            f"Over={over_number}, "
                            f"delivery_number={delivery_number}"
                        ),
                    )

                if delivery_ball <= 0:
                    record_issue(
                        "invalid_delivery_number",
                        f"Invalid ball sequence: {delivery_number}",
                    )

            # 4. Actual delivery validation.
            if actual_delivery is not None:

                if parse_delivery_number(actual_delivery) is None:
                    record_issue(
                        "invalid_actual_delivery",
                        f"Invalid actual_delivery: {actual_delivery}",
                    )

            # 5. Negative run validation.
            if (
                batter_runs is not None
                and batter_runs < 0
            ) or (
                total_extras is not None
                and total_extras < 0
            ) or (
                total_runs is not None
                and total_runs < 0
            ):

                record_issue(
                    "negative_runs",
                    (
                        f"Batter={batter_runs}, "
                        f"Extras={total_extras}, "
                        f"Total={total_runs}"
                    ),
                )

            # 6. Run calculation validation.
            if (
                batter_runs is not None
                and total_extras is not None
                and total_runs is not None
                and total_runs != batter_runs + total_extras
            ):

                record_issue(
                    "run_calculation_errors",
                    (
                        f"{batter_runs} + {total_extras} "
                        f"!= {total_runs}"
                    ),
                )

            # 7. Wicket validation.
            if wicket_count is None or wicket_count < 0:
                record_issue(
                    "invalid_wicket_counts",
                    f"Invalid wicket_count: {wicket_count}",
                )

            elif is_wicket != (wicket_count > 0):
                record_issue(
                    "invalid_wicket_counts",
                    (
                        f"is_wicket={is_wicket}, "
                        f"wicket_count={wicket_count}"
                    ),
                )

            # 8. Batting team consistency within an innings.
            innings_key = (match_id, innings)

            if batting_team is not None:

                if innings_key not in innings_teams:
                    innings_teams[innings_key] = batting_team

                elif innings_teams[innings_key] != batting_team:
                    record_issue(
                        "innings_team_changes",
                        (
                            f"Team changed from "
                            f"{innings_teams[innings_key]} "
                            f"to {batting_team}"
                        ),
                    )

    print(f"\nCOMPETITION: {competition.upper()}")
    print("-" * 75)

    for check, value in stats.items():
        print(f"{check}: {value}")

    for check, value in stats.items():
        if check != "deliveries":
            global_summary[check] += value

    global_summary["deliveries"] += stats["deliveries"]


# --------------------------------------------------
# GLOBAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 75)
print("GLOBAL DELIVERY VALIDATION SUMMARY")
print("=" * 75)

for check, value in global_summary.items():
    print(f"{check}: {value}")


# --------------------------------------------------
# ISSUE SAMPLES
# --------------------------------------------------

print("\nISSUE SAMPLES")
print("-" * 75)

for issue, samples in issue_samples.items():

    if samples:
        print(f"\n{issue}:")

        for sample in samples:
            print(sample)


# --------------------------------------------------
# FINAL STATUS
# --------------------------------------------------

all_issues = sum(
    value
    for key, value in global_summary.items()
    if key != "deliveries"
)

print("\n" + "=" * 75)

if all_issues == 0:
    print("RESULT: ALL DELIVERY-LEVEL CHECKS PASSED")
else:
    print("RESULT: ISSUES FOUND - INVESTIGATION REQUIRED")

print("=" * 75)
