
from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path("dataset/raw")

DATASETS = {
    "BBL": BASE_DIR / "bbl_csv",
    "T20I": BASE_DIR / "t20s_csv",
    "WPL": BASE_DIR / "wpl_csv",
    "IPL": BASE_DIR / "ipl_json",
}


def inspect_csv(name, folder):
    files = sorted(folder.glob("*.csv"))

    print("\n" + "=" * 65)
    print(f"{name} DATASET")
    print("=" * 65)
    print(f"Total match files: {len(files)}")

    if not files:
        print("No CSV files found.")
        return

    sample_file = files[0]
    df = pd.read_csv(sample_file, nrows=5)

    print(f"\nSample file: {sample_file.name}")
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nSample records:")
    print(df.head(3).to_string(index=False))


def inspect_json(name, folder):
    files = sorted(folder.glob("*.json"))

    print("\n" + "=" * 65)
    print(f"{name} DATASET")
    print("=" * 65)
    print(f"Total match files: {len(files)}")

    if not files:
        print("No JSON files found.")
        return

    sample_file = files[0]

    with open(sample_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\nSample file: {sample_file.name}")
    print("\nTop-level keys:")
    print(list(data.keys()))

    print("\nMatch information:")
    print(json.dumps(data.get("info", {}), indent=2)[:2000])

    innings = data.get("innings", [])

    if innings:
        first_over = innings[0].get("overs", [])
        if first_over:
            deliveries = first_over[0].get("deliveries", [])
            if deliveries:
                print("\nSample delivery:")
                print(json.dumps(deliveries[0], indent=2))


def main():
    for name, folder in DATASETS.items():
        if not folder.exists():
            print(f"\nMissing folder: {folder}")
            continue

        if name == "IPL":
            inspect_json(name, folder)
        else:
            inspect_csv(name, folder)


if __name__ == "__main__":
    main()
