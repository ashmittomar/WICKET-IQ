
from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("dataset/processed/deliveries")

OUTPUT_DIR = Path("dataset/processed/features")

COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

REQUIRED_COLUMNS = [
    "match_id",
    "competition",
    "innings",
    "batter",
    "batter_runs",
    "wides",
]


# ============================================================
# MAIN FUNCTION
# ============================================================

def build_batter_features():

    print("\nWICKET-IQ: BATTER FEATURE ENGINEERING")
    print("=" * 70)

    competition_results = []

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # PROCESS EACH COMPETITION
    # --------------------------------------------------------

    for competition in COMPETITIONS:

        file_path = (
            DATA_DIR / f"{competition}_deliveries.parquet"
        )

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        print(f"\nProcessing {competition.upper()}...")

        # Load only the columns required for batter analysis.
        df = pd.read_parquet(
            file_path,
            columns=REQUIRED_COLUMNS,
        )

        # ----------------------------------------------------
        # DATA CLEANING
        # ----------------------------------------------------

        df["batter"] = (
            df["batter"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        df = df[df["batter"] != ""].copy()

        numeric_columns = [
            "batter_runs",
            "wides",
            "innings",
        ]

        for column in numeric_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            ).fillna(0)

        # ----------------------------------------------------
        # FEATURE CREATION
        # ----------------------------------------------------

        # A wide is not counted as a ball faced.
        # No-balls are counted as balls faced.
        df["ball_faced"] = (
            df["wides"] == 0
        ).astype(int)

        # Batter-scored boundaries.
        df["fours"] = (
            df["batter_runs"] == 4
        ).astype(int)

        df["sixes"] = (
            df["batter_runs"] == 6
        ).astype(int)

        df["boundary_runs"] = np.where(
            df["batter_runs"].isin([4, 6]),
            df["batter_runs"],
            0,
        )

        # Unique innings identifier.
        df["innings_key"] = (
            df["match_id"].astype(str)
            + "_"
            + df["innings"].astype(str)
        )

        # ----------------------------------------------------
        # GROUP BY BATTER
        # ----------------------------------------------------

        batter_features = (
            df.groupby(
                ["competition", "batter"],
                as_index=False,
            )
            .agg(
                matches_played=(
                    "match_id",
                    "nunique",
                ),

                innings_played=(
                    "innings_key",
                    "nunique",
                ),

                total_runs=(
                    "batter_runs",
                    "sum",
                ),

                balls_faced=(
                    "ball_faced",
                    "sum",
                ),

                fours=(
                    "fours",
                    "sum",
                ),

                sixes=(
                    "sixes",
                    "sum",
                ),

                boundary_runs=(
                    "boundary_runs",
                    "sum",
                ),
            )
        )

        # ----------------------------------------------------
        # DERIVED STATISTICS
        # ----------------------------------------------------

        batter_features["strike_rate"] = np.where(
            batter_features["balls_faced"] > 0,

            (
                batter_features["total_runs"]
                / batter_features["balls_faced"]
            ) * 100,

            np.nan,
        )

        batter_features["average_runs_per_innings"] = np.where(
            batter_features["innings_played"] > 0,

            (
                batter_features["total_runs"]
                / batter_features["innings_played"]
            ),

            np.nan,
        )

        batter_features["boundary_percentage"] = np.where(
            batter_features["total_runs"] > 0,

            (
                batter_features["boundary_runs"]
                / batter_features["total_runs"]
            ) * 100,

            np.nan,
        )

        batter_features["runs_per_match"] = np.where(
            batter_features["matches_played"] > 0,

            (
                batter_features["total_runs"]
                / batter_features["matches_played"]
            ),

            np.nan,
        )

        # Round derived statistics.
        derived_columns = [
            "strike_rate",
            "average_runs_per_innings",
            "boundary_percentage",
            "runs_per_match",
        ]

        batter_features[derived_columns] = (
            batter_features[derived_columns].round(2)
        )

        # ----------------------------------------------------
        # SORT RESULTS
        # ----------------------------------------------------

        batter_features = batter_features.sort_values(
            "total_runs",
            ascending=False,
        ).reset_index(drop=True)

        competition_results.append(
            batter_features
        )

        print(
            "Unique batters:",
            f"{len(batter_features):,}",
        )

        print(
            "Total runs:",
            f"{batter_features['total_runs'].sum():,}",
        )

        print(
            "Total balls faced:",
            f"{batter_features['balls_faced'].sum():,}",
        )

    # --------------------------------------------------------
    # COMBINE ALL COMPETITIONS
    # --------------------------------------------------------

    final_df = pd.concat(
        competition_results,
        ignore_index=True,
    )

    final_df = final_df.sort_values(
        ["competition", "total_runs"],
        ascending=[True, False],
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR / "batter_features.parquet"
    )

    final_df.to_parquet(
        output_file,
        index=False,
        engine="pyarrow",
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BATTER FEATURE ENGINEERING SUMMARY")
    print("=" * 70)

    print(
        "Total unique competition-batter records:",
        f"{len(final_df):,}",
    )

    print(
        "Total unique batter names across competitions:",
        f"{final_df['batter'].nunique():,}",
    )

    print(
        "Total runs:",
        f"{final_df['total_runs'].sum():,}",
    )

    print(
        "Total balls faced:",
        f"{final_df['balls_faced'].sum():,}",
    )

    print("\nCompetition-wise batter counts:")

    print(
        final_df.groupby("competition")["batter"]
        .nunique()
    )

    print("\nTop 10 batters by runs within each competition:")

    for competition in COMPETITIONS:

        print(f"\n{competition.upper()}")

        top_batters = (
            final_df[
                final_df["competition"]
                == competition.upper()
            ]
            .head(10)
        )

        print(
            top_batters[
                [
                    "batter",
                    "matches_played",
                    "total_runs",
                    "balls_faced",
                    "strike_rate",
                ]
            ].to_string(index=False)
        )

    print("\nOutput saved to:")
    print(output_file)

    print("\nBATTER FEATURE ENGINEERING COMPLETED")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    build_batter_features()
