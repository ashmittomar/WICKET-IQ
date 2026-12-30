
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from process_json import parse_json_match
from standardize_data import standardize_json


INPUT_DIR = Path("dataset/raw/ipl_json")
OUTPUT_FILE = Path(
    "dataset/processed/deliveries/ipl_deliveries.parquet"
)

files = sorted(INPUT_DIR.glob("*.json"))

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

writer = None

total_deliveries = 0
total_runs = 0
total_wickets = 0
failed = []

print("\nREBUILDING CORRECTED IPL DATASET")
print("=" * 60)
print("Files found:", len(files))

try:
    for index, file_path in enumerate(files, start=1):

        try:
            df, metadata = parse_json_match(file_path)
            df = standardize_json(df)

            table = pa.Table.from_pandas(
                df,
                preserve_index=False
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    OUTPUT_FILE,
                    table.schema,
                    compression="snappy"
                )
            else:
                table = table.cast(writer.schema)

            writer.write_table(table)

            total_deliveries += len(df)
            total_runs += int(df["total_runs"].sum())
            total_wickets += int(df["wicket_count"].sum())

        except Exception as error:
            failed.append({
                "match_id": file_path.stem,
                "error": str(error),
            })

        if index % 100 == 0 or index == len(files):
            print(
                f"Progress: {index}/{len(files)} | "
                f"Failed: {len(failed)}"
            )

finally:
    if writer is not None:
        writer.close()

print("\nREBUILD SUMMARY")
print("=" * 60)
print("Matches:", len(files))
print("Failed:", len(failed))
print("Deliveries:", total_deliveries)
print("Runs:", total_runs)
print("Wickets:", total_wickets)
print("Output:", OUTPUT_FILE)

if failed:
    import pandas as pd

    failure_file = Path(
        "reports/data_quality/ipl_rebuild_failures.csv"
    )

    pd.DataFrame(failed).to_csv(
        failure_file,
        index=False
    )

    print("Failure report:", failure_file)
