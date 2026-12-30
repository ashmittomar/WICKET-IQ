
from pathlib import Path

import pandas as pd

from process_json import parse_json_match


IPL_DIR = Path("dataset/raw/ipl_json")

files = sorted(IPL_DIR.glob("*.json"))

total_matches = 0
failed_matches = 0
total_deliveries = 0
total_runs = 0
total_wickets = 0
duplicate_keys = 0

failed_records = []

print("\nVALIDATING CORRECTED IPL DELIVERY SEQUENCES")
print("=" * 65)

for index, file_path in enumerate(files, start=1):

    try:
        df, metadata = parse_json_match(file_path)

        keys = [
            "match_id",
            "innings",
            "over_number",
            "delivery_number",
        ]

        duplicates = int(
            df.duplicated(subset=keys).sum()
        )

        duplicate_keys += duplicates

        if duplicates > 0:
            failed_matches += 1
            failed_records.append({
                "match_id": file_path.stem,
                "issue": f"{duplicates} duplicate delivery keys",
            })

        total_matches += 1
        total_deliveries += len(df)
        total_runs += int(df["total_runs"].sum())
        total_wickets += int(df["wicket_count"].sum())

    except Exception as error:

        failed_matches += 1

        failed_records.append({
            "match_id": file_path.stem,
            "issue": str(error),
        })

    if index % 100 == 0 or index == len(files):
        print(
            f"Progress: {index}/{len(files)} | "
            f"Matches processed: {total_matches} | "
            f"Failed: {failed_matches}"
        )

print("\n" + "=" * 65)
print("IPL VALIDATION SUMMARY")
print("=" * 65)

print("Total files:", len(files))
print("Successfully parsed:", total_matches)
print("Failed matches:", failed_matches)
print("Total deliveries:", total_deliveries)
print("Total runs:", total_runs)
print("Total wickets:", total_wickets)
print("Duplicate delivery keys:", duplicate_keys)

if failed_records:

    report = pd.DataFrame(failed_records)

    output = Path(
        "reports/data_quality/ipl_sequence_failures.csv"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)

    print("\nFailure report:", output)
else:
    print("\nAll IPL matches passed sequence validation.")
