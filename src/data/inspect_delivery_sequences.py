
from pathlib import Path

import pyarrow.parquet as pq


DATA_DIR = Path("dataset/processed/deliveries")

COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

COLUMNS = [
    "match_id",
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


print("\nDELIVERY SEQUENCE INSPECTION")
print("=" * 75)


for competition in COMPETITIONS:

    file_path = DATA_DIR / f"{competition}_deliveries.parquet"

    parquet_file = pq.ParquetFile(file_path)

    print(f"\nCOMPETITION: {competition.upper()}")
    print("-" * 75)

    print("Parquet schema:")
    print(parquet_file.schema)

    df = parquet_file.read_row_group(0, columns=COLUMNS).to_pandas()

    print("\nFirst 10 deliveries:")
    print(
        df[COLUMNS].head(10).to_string(index=False)
    )

    print("\nUnique innings in sample:")
    print(sorted(df["innings"].dropna().unique().tolist()))

    print("\nUnique over numbers in sample:")
    print(sorted(df["over_number"].dropna().unique().tolist())[:15])

    print("\nDelivery number examples:")
    print(
        df["delivery_number"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .head(15)
        .tolist()
    )

    print("\nActual delivery examples:")
    print(
        df["actual_delivery"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .head(15)
        .tolist()
    )

    del df


print("\n" + "=" * 75)
print("INSPECTION COMPLETED")
