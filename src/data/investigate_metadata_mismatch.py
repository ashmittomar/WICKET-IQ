
import json
from pathlib import Path

def extract_scalar(value):
    """Extract a scalar value from nested metadata lists."""
    while isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        value = value[0]

    if value is None:
        return None

    return str(value).strip()

METADATA_FILE = Path("dataset/processed/match_metadata.jsonl")

print("\nCOMPACT METADATA INVESTIGATION")
print("=" * 65)

affected = 0

with METADATA_FILE.open("r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        record = json.loads(line)
        nested = json.loads(record.get("metadata_json", "{}"))

        outer_id = record.get("match_id")
        outer_comp = record.get("competition")

        nested_id = nested.get("match_id")
        nested_comp = nested.get("competition")

        if (
            str(nested_id) != str(outer_id)
            or str(nested_comp).upper() != str(outer_comp).upper()
        ):

            affected += 1

            print(f"\nAffected record #{affected}")
            print("Line:", line_number)
            print("Outer ID:", repr(outer_id))
            print("Outer competition:", repr(outer_comp))
            print("Nested ID:", repr(nested_id))
            print("Nested competition:", repr(nested_comp))
            print("Nested ID type:", type(nested_id).__name__)
            print("Nested keys:", list(nested.keys()))

            if affected == 3:
                break

print("\n" + "=" * 65)
print("Affected examples inspected:", affected)
