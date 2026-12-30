
import json
import traceback
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from process_csv import parse_csv_match
from process_json import parse_json_match
from standardize_data import standardize_csv, standardize_json


PROJECT_ROOT = Path(".")

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

COMPETITIONS = {
    "IPL": {
        "folder": RAW_DIR / "ipl_json",
        "extension": ".json",
        "format": "json",
    },
    "T20I": {
        "folder": RAW_DIR / "t20s_csv",
        "extension": ".csv",
        "format": "csv",
    },
    "BBL": {
        "folder": RAW_DIR / "bbl_csv",
        "extension": ".csv",
        "format": "csv",
    },
    "WPL": {
        "folder": RAW_DIR / "wpl_csv",
        "extension": ".csv",
        "format": "csv",
    },
}


def process_single_match(file_path, competition, file_format):

    if file_format == "csv":

        df, metadata, penalty_runs = parse_csv_match(
            file_path, competition
        )

        df = standardize_csv(df)

    else:

        df, metadata = parse_json_match(
            file_path, competition
        )

        penalty_runs = []

        df = standardize_json(df)

    return df, metadata, penalty_runs


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    delivery_dir = OUTPUT_DIR / "deliveries"
    delivery_dir.mkdir(parents=True, exist_ok=True)

    metadata_records = []
    report_records = []

    for competition, config in COMPETITIONS.items():

        folder = config["folder"]
        extension = config["extension"]
        file_format = config["format"]

        files = sorted(folder.glob(f"*{extension}"))

        print("\n" + "=" * 65)
        print(f"PROCESSING {competition}")
        print("=" * 65)
        print("Files found:", len(files))

        if not files:
            print("WARNING: No match files found.")
            continue

        output_file = (
            delivery_dir /
            f"{competition.lower()}_deliveries.parquet"
        )

        writer = None

        successful = 0
        failed = 0
        total_deliveries = 0
        total_runs = 0
        total_wickets = 0

        try:

            for index, file_path in enumerate(files, start=1):

                try:

                    df, metadata, penalty_runs = process_single_match(
                        file_path,
                        competition,
                        file_format,
                    )

                    if df.empty:
                        raise ValueError("No delivery records found.")

                    table = pa.Table.from_pandas(
                        df,
                        preserve_index=False
                    )

                    if writer is None:
                        writer = pq.ParquetWriter(
                            output_file,
                            table.schema,
                            compression="snappy"
                        )

                    else:
                        table = table.cast(writer.schema)

                    writer.write_table(table)

                    deliveries = len(df)
                    runs = int(df["total_runs"].sum())
                    wickets = int(df["wicket_count"].sum())

                    successful += 1
                    total_deliveries += deliveries
                    total_runs += runs
                    total_wickets += wickets

                    metadata_records.append({
                        "match_id": file_path.stem,
                        "competition": competition,
                        "metadata_json": json.dumps(
                            metadata, default=str
                        ),
                        "penalty_records_json": json.dumps(
                            penalty_runs, default=str
                        ),
                    })

                    report_records.append({
                        "match_id": file_path.stem,
                        "competition": competition,
                        "status": "SUCCESS",
                        "deliveries": deliveries,
                        "total_runs": runs,
                        "total_wickets": wickets,
                        "error": "",
                    })

                except Exception as error:

                    failed += 1

                    report_records.append({
                        "match_id": file_path.stem,
                        "competition": competition,
                        "status": "FAILED",
                        "deliveries": 0,
                        "total_runs": 0,
                        "total_wickets": 0,
                        "error": str(error),
                    })

                    print(
                        f"\nERROR: {file_path.name}: {error}"
                    )

                if index % 100 == 0 or index == len(files):

                    print(
                        f"Progress: {index}/{len(files)} | "
                        f"Success: {successful} | "
                        f"Failed: {failed}"
                    )

        finally:

            if writer is not None:
                writer.close()

        print("\nCOMPETITION SUMMARY")
        print("Successful:", successful)
        print("Failed:", failed)
        print("Deliveries:", total_deliveries)
        print("Total runs:", total_runs)
        print("Total wickets:", total_wickets)
        print("Output:", output_file)

    # Save match metadata separately.
    metadata_file = OUTPUT_DIR / "match_metadata.jsonl"

    pd.DataFrame(metadata_records).to_json(
        metadata_file,
        orient="records",
        lines=True
    )

    # Save processing report.
    report_file = OUTPUT_DIR / "processing_report.csv"

    report_df = pd.DataFrame(report_records)
    report_df.to_csv(report_file, index=False)

    print("\n" + "=" * 65)
    print("FULL DATASET PROCESSING COMPLETED")
    print("=" * 65)

    if not report_df.empty:

        print("\nStatus summary:")
        print(report_df["status"].value_counts())

        print("\nCompetition summary:")
        print(
            report_df.groupby("competition").agg(
                matches=("match_id", "count"),
                deliveries=("deliveries", "sum"),
                runs=("total_runs", "sum"),
                wickets=("total_wickets", "sum"),
            )
        )

    print("\nMetadata saved:", metadata_file)
    print("Report saved:", report_file)


if __name__ == "__main__":
    main()
