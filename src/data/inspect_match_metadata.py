
import json
from pathlib import Path

METADATA_FILE = Path("dataset/processed/match_metadata.jsonl")

print("\nMATCH METADATA INSPECTION")
print("=" * 65)

if not METADATA_FILE.exists():
    raise FileNotFoundError(f"File not found: {METADATA_FILE}")

total_records = 0

with METADATA_FILE.open("r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        record = json.loads(line)
        total_records += 1

        if total_records <= 3:
            print(f"\nRECORD {total_records}")
            print("-" * 65)
            print(json.dumps(record, indent=4, ensure_ascii=False))

        if total_records == 3:
            break

print("\n" + "=" * 65)
print("Total records inspected:", total_records)
print("Metadata file:", METADATA_FILE)
