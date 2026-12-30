
from pathlib import Path

import pandas as pd


DATA_DIR = Path("dataset/processed")

ADVANCED_FILE = DATA_DIR / "advanced_innings_stats.parquet"
SUMMARY_FILE = DATA_DIR / "innings_summary.parquet"


def main():

    print("\nWICKET-IQ FINAL ADVANCED STATISTICS AUDIT")
    print("=" * 70)

    # --------------------------------------------------
    # 1. LOAD DATASETS
    # --------------------------------------------------

    advanced = pd.read_parquet(ADVANCED_FILE)
    summary = pd.read_parquet(SUMMARY_FILE)

    print("\nDATASET INFORMATION")
    print("-" * 70)

    print("Advanced dataset:", advanced.shape)
    print("Innings summary:", summary.shape)

    # --------------------------------------------------
    # 2. UNIQUE INNINGS IDENTIFICATION
    # --------------------------------------------------

    keys = [
        "match_id",
        "competition",
        "innings",
        "batting_team",
    ]

    duplicate_count = advanced.duplicated(
        subset=keys
    ).sum()

    print("\n1. UNIQUE INNINGS CHECK")
    print("-" * 70)

    print("Total innings:", len(advanced))
    print("Duplicate innings:", duplicate_count)

    # --------------------------------------------------
    # 3. RUN CALCULATION
    # --------------------------------------------------

    run_errors = (
        advanced["batter_runs"]
        + advanced["total_extras"]
        != advanced["total_runs"]
    ).sum()

    print("\n2. RUN CALCULATION CHECK")
    print("-" * 70)

    print("Run calculation errors:", run_errors)

    # --------------------------------------------------
    # 4. PHASE RUN VALIDATION
    # --------------------------------------------------

    phase_runs = (
        advanced["powerplay_runs"]
        + advanced["middle_overs_runs"]
        + advanced["death_overs_runs"]
    )

    phase_errors = (
        phase_runs != advanced["total_runs"]
    ).sum()

    print("\n3. PHASE-WISE RUN CHECK")
    print("-" * 70)

    print("Phase calculation errors:", phase_errors)

    # --------------------------------------------------
    # 5. LEGAL DELIVERY VALIDATION
    # --------------------------------------------------

    invalid_legal_balls = (
        (advanced["legal_balls"] < 0)
        | (
            advanced["legal_balls"]
            > advanced["recorded_deliveries"]
        )
    ).sum()

    print("\n4. LEGAL DELIVERY CHECK")
    print("-" * 70)

    print("Invalid legal-ball records:", invalid_legal_balls)

    # --------------------------------------------------
    # 6. BOUNDARY VALIDATION
    # --------------------------------------------------

    invalid_boundaries = (
        (advanced["boundary_runs"] < 0)
        | (
            advanced["boundary_runs"]
            > advanced["batter_runs"]
        )
    ).sum()

    print("\n5. BOUNDARY CHECK")
    print("-" * 70)

    print("Invalid boundary records:", invalid_boundaries)

    # --------------------------------------------------
    # 7. WICKET RECONCILIATION
    # --------------------------------------------------

    print("\n6. WICKET RECONCILIATION")
    print("-" * 70)

    recorded_wickets = advanced[
        "total_wickets_recorded"
    ].sum()

    calculated_wickets = advanced[
        "team_wickets"
    ].sum()

    print("Recorded wickets:", int(recorded_wickets))
    print("Calculated team wickets:", int(calculated_wickets))

    # --------------------------------------------------
    # 8. COMPARE WITH INNINGS SUMMARY
    # --------------------------------------------------

    comparison = advanced.merge(
        summary,
        on=keys,
        how="outer",
        suffixes=("_advanced", "_summary"),
        indicator=True,
    )

    missing_from_summary = (
        comparison["_merge"] == "left_only"
    ).sum()

    missing_from_advanced = (
        comparison["_merge"] == "right_only"
    ).sum()

    matched = comparison[
        comparison["_merge"] == "both"
    ]

    run_mismatches = (
        matched["total_runs_advanced"]
        != matched["total_runs_summary"]
    ).sum()

    print("\n7. INNINGS SUMMARY COMPARISON")
    print("-" * 70)

    print("Matched innings:", len(matched))
    print("Missing from summary:", missing_from_summary)
    print("Missing from advanced:", missing_from_advanced)
    print("Run total mismatches:", run_mismatches)

    # --------------------------------------------------
    # 9. MISSING VALUES
    # --------------------------------------------------

    print("\n8. MISSING VALUE CHECK")
    print("-" * 70)

    missing = advanced.isna().sum()

    print(
        missing[missing > 0].to_string()
        if missing.any()
        else "No missing values."
    )

    # --------------------------------------------------
    # 10. COMPETITION SUMMARY
    # --------------------------------------------------

    print("\n9. COMPETITION SUMMARY")
    print("-" * 70)

    report = advanced.groupby("competition").agg(
        matches=("match_id", "nunique"),
        innings=("match_id", "size"),
        runs=("total_runs", "sum"),
        deliveries=("recorded_deliveries", "sum"),
        legal_balls=("legal_balls", "sum"),
        wickets=("total_wickets_recorded", "sum"),
        team_wickets=("team_wickets", "sum"),
    )

    print(report.to_string())

    # --------------------------------------------------
    # 11. FINAL STATUS
    # --------------------------------------------------

    checks = {
        "Unique innings": duplicate_count == 0,
        "Run calculations": run_errors == 0,
        "Phase-wise runs": phase_errors == 0,
        "Legal deliveries": invalid_legal_balls == 0,
        "Boundary calculations": invalid_boundaries == 0,
        "Summary coverage": (
            missing_from_summary == 0
            and missing_from_advanced == 0
        ),
        "Summary run totals": run_mismatches == 0,
    }

    print("\n" + "=" * 70)
    print("FINAL AUDIT RESULTS")
    print("=" * 70)

    for name, passed in checks.items():
        print(
            f"{name:<30} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if all(checks.values()):
        print("\nALL STRUCTURAL AND AGGREGATION CHECKS PASSED.")
    else:
        print("\nSOME CHECKS FAILED. INVESTIGATION REQUIRED.")


if __name__ == "__main__":
    main()
