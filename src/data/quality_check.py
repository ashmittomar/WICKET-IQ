
from pathlib import Path
import json

import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(".")
DELIVERY_DIR = PROJECT_ROOT / "dataset/processed/deliveries"
REPORT_DIR = PROJECT_ROOT / "reports/data_quality"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

REQUIRED_COLUMNS = [
    "match_id",
    "competition",
    "innings",
    "batting_team",
    "over_number",
    "delivery_number",
    "batter",
    "bowler",
    "batter_runs",
    "total_extras",
    "total_runs",
    "is_wicket",
    "wicket_count",
]


def audit_file(competition):

    file_path = DELIVERY_DIR / f"{competition}_deliveries.parquet"

    if not file_path.exists():
        print(f"Missing file: {file_path}")
        return None, []

    parquet_file = pq.ParquetFile(file_path)

    available_columns = parquet_file.schema.names

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in available_columns
    ]

    if missing_columns:
        raise ValueError(
            f"{competition}: Missing required columns: {missing_columns}"
        )

    stats = {
        "competition": competition.upper(),
        "total_deliveries": 0,
        "unique_matches": 0,
        "total_runs": 0,
        "total_wickets": 0,
        "missing_values": 0,
        "blank_match_ids": 0,
        "blank_batters": 0,
        "blank_bowlers": 0,
        "negative_runs": 0,
        "run_calculation_errors": 0,
        "invalid_innings": 0,
        "negative_overs": 0,
        "wicket_flag_errors": 0,
        "negative_wicket_counts": 0,
        "duplicate_keys_within_batches": 0,
    }

    match_ids = set()
    issue_samples = []

    columns_to_read = [
        "match_id",
        "competition",
        "innings",
        "batting_team",
        "over_number",
        "delivery_number",
        "batter",
        "bowler",
        "batter_runs",
        "total_extras",
        "total_runs",
        "is_wicket",
        "wicket_count",
    ]

    for batch in parquet_file.iter_batches(
        batch_size=100_000,
        columns=columns_to_read
    ):

        df = batch.to_pandas()

        stats["total_deliveries"] += len(df)

        # Missing values
        stats["missing_values"] += int(
            df.isna().sum().sum()
        )

        # Match and player identifiers
        stats["blank_match_ids"] += int(
            df["match_id"].fillna("").astype(str).str.strip().eq("").sum()
        )

        stats["blank_batters"] += int(
            df["batter"].fillna("").astype(str).str.strip().eq("").sum()
        )

        stats["blank_bowlers"] += int(
            df["bowler"].fillna("").astype(str).str.strip().eq("").sum()
        )

        match_ids.update(
            df["match_id"].dropna().astype(str).unique()
        )

        # Run calculations
        stats["total_runs"] += int(df["total_runs"].sum())
        stats["total_wickets"] += int(df["wicket_count"].sum())

        run_mismatch = (
            df["total_runs"] !=
            df["batter_runs"] + df["total_extras"]
        )

        stats["run_calculation_errors"] += int(
            run_mismatch.sum()
        )

        negative_runs = (
            (df["batter_runs"] < 0) |
            (df["total_extras"] < 0) |
            (df["total_runs"] < 0)
        )

        stats["negative_runs"] += int(
            negative_runs.sum()
        )

        # Innings and over validation
        stats["invalid_innings"] += int(
            (df["innings"] <= 0).sum()
        )

        stats["negative_overs"] += int(
            (df["over_number"] < 0).sum()
        )

        # Wicket validation
        expected_wicket_flag = df["wicket_count"] > 0

        wicket_mismatch = (
            df["is_wicket"].astype(bool) != expected_wicket_flag
        )

        stats["wicket_flag_errors"] += int(
            wicket_mismatch.sum()
        )

        stats["negative_wicket_counts"] += int(
            (df["wicket_count"] < 0).sum()
        )

        # Check repeated delivery identifiers within each batch.
        duplicate_keys = df.duplicated(
            subset=[
                "match_id",
                "innings",
                "over_number",
                "delivery_number",
            ],
            keep=False
        )

        stats["duplicate_keys_within_batches"] += int(
            duplicate_keys.sum()
        )

        # Save a few examples for investigation.
        if len(issue_samples) < 100:

            issue_mask = (
                run_mismatch |
                negative_runs |
                wicket_mismatch |
                (df["innings"] <= 0) |
                (df["over_number"] < 0) |
                duplicate_keys
            )

            examples = df.loc[issue_mask].head(
                100 - len(issue_samples)
            )

            for _, row in examples.iterrows():
                issue_samples.append({
                    "competition": competition.upper(),
                    "match_id": row["match_id"],
                    "innings": row["innings"],
                    "over_number": row["over_number"],
                    "delivery_number": row["delivery_number"],
                    "batter": row["batter"],
                    "bowler": row["bowler"],
                    "batter_runs": row["batter_runs"],
                    "total_extras": row["total_extras"],
                    "total_runs": row["total_runs"],
                    "is_wicket": row["is_wicket"],
                    "wicket_count": row["wicket_count"],
                })

    stats["unique_matches"] = len(match_ids)

    return stats, issue_samples


def main():

    all_stats = []
    all_issues = []

    print("\nSTARTING WICKET-IQ DATA QUALITY AUDIT")
    print("=" * 65)

    for competition in COMPETITIONS:

        print(f"\nAuditing {competition.upper()}...")

        stats, issues = audit_file(competition)

        if stats is None:
            continue

        all_stats.append(stats)
        all_issues.extend(issues)

        print("Matches:", stats["unique_matches"])
        print("Deliveries:", stats["total_deliveries"])
        print("Total runs:", stats["total_runs"])
        print("Total wickets:", stats["total_wickets"])
        print("Run calculation errors:", stats["run_calculation_errors"])
        print("Wicket flag errors:", stats["wicket_flag_errors"])

    report = pd.DataFrame(all_stats)

    report_path = REPORT_DIR / "initial_quality_report.csv"
    report.to_csv(report_path, index=False)

    issues_path = REPORT_DIR / "quality_issue_samples.csv"
    pd.DataFrame(all_issues).to_csv(
        issues_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("OVERALL QUALITY AUDIT")
    print("=" * 65)

    if not report.empty:

        numeric_columns = [
            "total_deliveries",
            "unique_matches",
            "total_runs",
            "total_wickets",
            "missing_values",
            "run_calculation_errors",
            "wicket_flag_errors",
            "duplicate_keys_within_batches",
        ]

        print(report[numeric_columns].to_string(index=False))

        print("\nTOTAL DELIVERIES:", report["total_deliveries"].sum())
        print("TOTAL MATCHES:", report["unique_matches"].sum())

    print("\nReports saved:")
    print(report_path)
    print(issues_path)


if __name__ == "__main__":
    main()
