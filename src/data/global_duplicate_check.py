
from pathlib import Path

import pyarrow.parquet as pq


DATA_DIR = Path("dataset/processed/deliveries")
COMPETITIONS = ["ipl", "t20i", "bbl", "wpl"]

KEY_COLUMNS = [
    "match_id",
    "innings",
    "over_number",
    "delivery_number",
]

total_duplicate_keys = 0
total_exact_duplicates = 0
total_rows = 0
total_non_contiguous_matches = 0

print("\nGLOBAL DUPLICATE VALIDATION")
print("=" * 65)

for competition in COMPETITIONS:

    file_path = DATA_DIR / f"{competition}_deliveries.parquet"

    if not file_path.exists():
        print(f"\nFile not found: {file_path}")
        continue

    parquet_file = pq.ParquetFile(file_path)

    seen_keys = set()
    exact_seen = set()

    duplicate_keys = 0
    exact_duplicates = 0
    rows = 0
    non_contiguous_matches = 0

    current_match_id = None
    completed_matches = set()

    # Read Parquet data in batches.
    for batch in parquet_file.iter_batches(batch_size=50000):

        df = batch.to_pandas()

        rows += len(df)

        # Process each complete row.
        for row in df.itertuples(index=False, name=None):

            row_data = dict(zip(df.columns, row))

            match_id = row_data["match_id"]

            # A new match has started.
            if match_id != current_match_id:

                # Remember the previous match.
                if current_match_id is not None:
                    completed_matches.add(current_match_id)

                # Check whether this match appeared earlier.
                if match_id in completed_matches:
                    non_contiguous_matches += 1

                current_match_id = match_id

                # Reset sets for the new match.
                seen_keys.clear()
                exact_seen.clear()

            # Check delivery key duplicates.
            key = tuple(row_data[col] for col in KEY_COLUMNS)

            if key in seen_keys:
                duplicate_keys += 1
            else:
                seen_keys.add(key)

            # Check exact duplicate rows across all columns.
            if row in exact_seen:
                exact_duplicates += 1
            else:
                exact_seen.add(row)

    print(f"\nCompetition: {competition.upper()}")
    print("Deliveries:", rows)
    print("Duplicate delivery keys:", duplicate_keys)
    print("Exact duplicate rows:", exact_duplicates)
    print("Non-contiguous matches:", non_contiguous_matches)

    total_rows += rows
    total_duplicate_keys += duplicate_keys
    total_exact_duplicates += exact_duplicates
    total_non_contiguous_matches += non_contiguous_matches

    del seen_keys
    del exact_seen
    del completed_matches

print("\n" + "=" * 65)
print("GLOBAL SUMMARY")
print("=" * 65)

print("Total deliveries:", total_rows)
print("Duplicate delivery keys:", total_duplicate_keys)
print("Exact duplicate rows:", total_exact_duplicates)
print("Non-contiguous matches:", total_non_contiguous_matches)

print("\nValidation completed.")
