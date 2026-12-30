
import pandas as pd

file_path = "dataset/processed/deliveries/ipl_deliveries.parquet"

columns = [
    "match_id",
    "innings",
    "over_number",
    "delivery_number",
    "actual_delivery",
    "batter",
    "non_striker",
    "bowler",
    "batter_runs",
    "total_extras",
    "total_runs",
    "is_wicket",
    "wicket_count",
]

df = pd.read_parquet(file_path, columns=columns)

key_columns = [
    "match_id",
    "innings",
    "over_number",
    "delivery_number",
]

duplicates = df[
    df.duplicated(subset=key_columns, keep=False)
].copy()

print("\nDUPLICATE INVESTIGATION")
print("=" * 65)

print("Total IPL deliveries:", len(df))
print("Rows involved in duplicate keys:", len(duplicates))
print(
    "Unique duplicate key groups:",
    duplicates.groupby(key_columns).ngroups
)

print("\nFIRST 30 DUPLICATE RECORDS")
print("=" * 65)

print(
    duplicates.sort_values(key_columns)
    .head(30)
    .to_string(index=False)
)

print("\nEXACTLY IDENTICAL DELIVERY ROWS")
print("=" * 65)

print(
    "Exact duplicate rows:",
    int(df.duplicated(keep=False).sum())
)

print("\nDUPLICATES WITH DIFFERENT DELIVERY DETAILS")
print("=" * 65)

group_sizes = duplicates.groupby(key_columns).size()

print("Largest duplicate groups:")
print(group_sizes.sort_values(ascending=False).head(10))
