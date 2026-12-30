
import json
from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq


METADATA_FILE = Path("dataset/processed/match_metadata.jsonl")
DELIVERY_DIR = Path("dataset/processed/deliveries")

COMPETITIONS = ["IPL", "T20I", "BBL", "WPL"]


def normalize(value):
    """Convert a value into a normalized uppercase string."""
    if value is None:
        return ""

    return str(value).strip().upper()


def extract_scalar(value):
    """Extract a scalar value from nested metadata lists."""
    while isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None

        value = value[0]

    if value is None:
        return None

    return str(value).strip()


print("\nMATCH METADATA VALIDATION")
print("=" * 75)


# --------------------------------------------------
# 1. Validate metadata records
# --------------------------------------------------

metadata_keys = set()
metadata_counts = Counter()

duplicate_metadata = []
invalid_json = []
nested_mismatches = []
metadata_competition_mismatches = []

metadata_records = 0

with METADATA_FILE.open("r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        metadata_records += 1

        try:
            record = json.loads(line)

        except json.JSONDecodeError:
            invalid_json.append(line_number)
            continue

        match_id = normalize(record.get("match_id"))
        competition = normalize(record.get("competition"))

        if not match_id or not competition:
            invalid_json.append(line_number)
            continue

        key = (competition, match_id)

        if key in metadata_keys:
            duplicate_metadata.append(key)

        else:
            metadata_keys.add(key)

        metadata_counts[competition] += 1

        # Validate nested metadata JSON.
        try:
            nested = json.loads(
                record.get("metadata_json", "{}")
            )

        except (json.JSONDecodeError, TypeError):
            invalid_json.append(line_number)
            continue

        if not isinstance(nested, dict):
            invalid_json.append(line_number)
            continue

        nested_match_id = extract_scalar(
            nested.get("match_id")
        )

        nested_competition = nested.get("competition")

        # Check nested match ID.
        if normalize(nested_match_id) != match_id:

            nested_mismatches.append(
                (line_number, match_id, nested_match_id)
            )

        # Competition is optional in CSV metadata.
        if nested_competition is not None:

            if normalize(nested_competition) != competition:

                metadata_competition_mismatches.append(
                    (line_number, competition, nested_competition)
                )


# --------------------------------------------------
# 2. Validate delivery datasets
# --------------------------------------------------

delivery_keys = set()
delivery_counts = Counter()

delivery_competition_mismatches = []

total_deliveries = 0

for competition in COMPETITIONS:

    competition_lower = competition.lower()

    file_path = (
        DELIVERY_DIR
        / f"{competition_lower}_deliveries.parquet"
    )

    if not file_path.exists():

        print(f"\nERROR: Missing file: {file_path}")
        continue

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=50000,
        columns=["match_id", "competition"]
    ):

        df = batch.to_pandas()

        total_deliveries += len(df)

        for match_id, row_competition in df.itertuples(
            index=False,
            name=None
        ):

            match_id = normalize(match_id)
            row_competition = normalize(row_competition)

            key = (row_competition, match_id)

            delivery_keys.add(key)
            delivery_counts[row_competition] += 1

            if row_competition != competition:

                delivery_competition_mismatches.append(
                    (competition, row_competition, match_id)
                )


# --------------------------------------------------
# 3. Compare metadata and delivery match IDs
# --------------------------------------------------

missing_metadata = delivery_keys - metadata_keys

metadata_without_deliveries = metadata_keys - delivery_keys


# --------------------------------------------------
# 4. Display metadata summary
# --------------------------------------------------

print("\nMETADATA SUMMARY")
print("-" * 75)

print("Total metadata records:", metadata_records)
print("Unique metadata matches:", len(metadata_keys))
print("Duplicate metadata records:", len(duplicate_metadata))
print("Invalid JSON records:", len(invalid_json))


# --------------------------------------------------
# 5. Display delivery summary
# --------------------------------------------------

print("\nDELIVERY SUMMARY")
print("-" * 75)

print("Total deliveries:", total_deliveries)
print("Unique delivery matches:", len(delivery_keys))


# --------------------------------------------------
# 6. Match ID consistency
# --------------------------------------------------

print("\nMATCH ID CONSISTENCY")
print("-" * 75)

print(
    "Delivery matches missing metadata:",
    len(missing_metadata)
)

print(
    "Metadata matches without deliveries:",
    len(metadata_without_deliveries)
)


# --------------------------------------------------
# 7. Nested metadata validation
# --------------------------------------------------

print("\nNESTED METADATA VALIDATION")
print("-" * 75)

print("Nested match ID mismatches:", len(nested_mismatches))

print(
    "Nested competition mismatches:",
    len(metadata_competition_mismatches)
)


# --------------------------------------------------
# 8. Competition validation
# --------------------------------------------------

print("\nDELIVERY COMPETITION VALIDATION")
print("-" * 75)

print(
    "Delivery competition mismatches:",
    len(delivery_competition_mismatches)
)


# --------------------------------------------------
# 9. Competition-wise summary
# --------------------------------------------------

print("\nCOMPETITION-WISE SUMMARY")
print("-" * 75)

print(
    f"{'Competition':<15}"
    f"{'Metadata Matches':>20}"
    f"{'Delivery Matches':>20}"
    f"{'Deliveries':>15}"
)

for competition in COMPETITIONS:

    metadata_match_count = metadata_counts[competition]

    delivery_match_count = sum(
        1
        for key in delivery_keys
        if key[0] == competition
    )

    print(
        f"{competition:<15}"
        f"{metadata_match_count:>20}"
        f"{delivery_match_count:>20}"
        f"{delivery_counts[competition]:>15}"
    )


# --------------------------------------------------
# 10. Compact issue samples
# --------------------------------------------------

print("\nISSUE SAMPLES")
print("-" * 75)

print("Duplicate metadata:", duplicate_metadata[:5])
print("Invalid JSON line numbers:", invalid_json[:5])
print("Missing metadata:", list(missing_metadata)[:5])

print(
    "Metadata without deliveries:",
    list(metadata_without_deliveries)[:5]
)

print("Nested ID mismatches:", nested_mismatches[:5])

print(
    "Nested competition mismatches:",
    metadata_competition_mismatches[:5]
)

print(
    "Delivery competition mismatches:",
    delivery_competition_mismatches[:5]
)


# --------------------------------------------------
# 11. Final validation result
# --------------------------------------------------

all_checks_passed = all([
    len(metadata_keys) == metadata_records,
    not duplicate_metadata,
    not invalid_json,
    not missing_metadata,
    not metadata_without_deliveries,
    not nested_mismatches,
    not metadata_competition_mismatches,
    not delivery_competition_mismatches,
    len(delivery_keys) == len(metadata_keys),
])

print("\n" + "=" * 75)

if all_checks_passed:

    print("RESULT: ALL MATCH METADATA CHECKS PASSED")

else:

    print("RESULT: ISSUES FOUND - INVESTIGATION REQUIRED")

print("=" * 75)
