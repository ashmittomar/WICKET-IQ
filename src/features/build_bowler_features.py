import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

competitions = ["ipl", "t20i", "bbl", "wpl"]

features = pd.read_parquet(
    "dataset/processed/features/bowler_features.parquet"
)

print("\nBOWLER FEATURE VALIDATION")
print("=" * 65)

for competition in competitions:

    parquet = pq.ParquetFile(
        Path("dataset/processed/deliveries")
        / f"{competition}_deliveries.parquet"
    )

    source_runs = 0

    for batch in parquet.iter_batches(
        batch_size=50000,
        columns=["batter_runs", "wides", "no_balls"]
    ):
        df = batch.to_pandas()

        source_runs += int(
            (
                df["batter_runs"].fillna(0)
                + df["wides"].fillna(0)
                + df["no_balls"].fillna(0)
            ).sum()
        )

    feature_runs = int(
        features.loc[
            features["competition"] == competition.upper(),
            "runs_conceded"
        ].sum()
    )

    print(f"\n{competition.upper()}")
    print("Source runs:", source_runs)
    print("Bowler feature runs:", feature_runs)
    print("Difference:", source_runs - feature_runs)

    assert source_runs == feature_runs

print("\nALL BOWLER RUN TOTALS MATCH.")