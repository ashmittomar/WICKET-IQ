
import json
import pandas as pd
from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = ROOT / "dataset/processed/features/match_features.parquet"
METADATA_FILE = ROOT / "dataset/processed/match_metadata.jsonl"
OUTPUT_DIR = ROOT / "dataset/processed/features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def unwrap(value):

    while isinstance(value, list) and len(value) == 1:
        value = value[0]

    return value


def load_ipl_metadata():

    records = []

    with open(METADATA_FILE, "r", encoding="utf-8") as file:

        for line in file:

            outer = json.loads(line)

            if str(outer["competition"]).upper() != "IPL":
                continue

            metadata = json.loads(outer["metadata_json"])

            outcome = metadata.get("outcome") or {}
            toss = metadata.get("toss") or {}
            teams = metadata.get("teams") or []

            if not isinstance(outcome, dict):
                outcome = {}

            if not isinstance(toss, dict):
                toss = {}

            if not isinstance(teams, list):
                teams = []

            records.append({

                "match_id": str(outer["match_id"]),

                "team_1": str(teams[0]) if len(teams) > 0 else None,

                "team_2": str(teams[1]) if len(teams) > 1 else None,

                "winner": (
                    str(outcome["winner"])
                    if outcome.get("winner") is not None
                    else None
                ),

                "toss_winner": (
                    str(toss["winner"])
                    if toss.get("winner") is not None
                    else None
                ),

                "toss_decision": (
                    str(toss["decision"])
                    if toss.get("decision") is not None
                    else None
                ),

                "season": str(metadata.get("season"))
                if metadata.get("season") is not None
                else None,

                "venue": str(metadata.get("venue"))
                if metadata.get("venue") is not None
                else None,

                "city": str(metadata.get("city"))
                if metadata.get("city") is not None
                else None,

                "match_type": str(metadata.get("match_type"))
                if metadata.get("match_type") is not None
                else None,

            })

    return pd.DataFrame(records)


# ==================================================
# MAIN
# ==================================================

def main():

    print("Loading match features...")

    features = pd.read_parquet(FEATURE_FILE)

    features["match_id"] = features["match_id"].astype(str)
    features["competition"] = features["competition"].astype(str).str.upper()

    # IPL only for initial supervised model
    ipl_features = features[
        features["competition"] == "IPL"
    ].copy()

    print("IPL feature records:", len(ipl_features))

    print("\nLoading IPL metadata...")

    metadata = load_ipl_metadata()

    print("IPL metadata records:", len(metadata))

    if metadata["match_id"].duplicated().any():
        raise ValueError("Duplicate IPL metadata match IDs found")

    # Merge
    dataset = ipl_features.merge(
        metadata,
        on="match_id",
        how="left",
        validate="one_to_one"
    )

    print("\nMerged IPL records:", len(dataset))

    print(
        "Missing teams:",
        dataset["team_1"].isna().sum()
    )

    print(
        "Missing winners:",
        dataset["winner"].isna().sum()
    )

    # Remove matches without winner
    labelled = dataset[
        dataset["winner"].notna()
    ].copy()

    # Validate winner belongs to participating teams
    valid_winner = (
        labelled["winner"].eq(labelled["team_1"]) |
        labelled["winner"].eq(labelled["team_2"])
    )

    invalid_count = int((~valid_winner).sum())

    print("Invalid winner labels:", invalid_count)

    if invalid_count:
        print(
            labelled.loc[
                ~valid_winner,
                ["match_id", "team_1", "team_2", "winner"]
            ].head(10).to_string(index=False)
        )

    labelled = labelled.loc[valid_winner].copy()

    # Explicitly convert metadata columns to strings.
    # This prevents mixed int/string Parquet errors.
    string_columns = [
        "match_id",
        "competition",
        "team_1",
        "team_2",
        "winner",
        "toss_winner",
        "toss_decision",
        "season",
        "venue",
        "city",
        "match_type",
    ]

    for column in string_columns:

        if column in labelled.columns:
            labelled[column] = labelled[column].astype("string")

    # Save
    output_file = OUTPUT_DIR / "ipl_training_dataset.parquet"

    labelled.to_parquet(
        output_file,
        index=False
    )

    # Report
    print("\n" + "=" * 65)
    print("IPL TRAINING DATASET COMPLETED")
    print("=" * 65)

    print("Total labelled IPL matches:", len(labelled))
    print("Dataset shape:", labelled.shape)

    print("\nWinner distribution:")

    print(
        labelled["winner"]
        .value_counts()
        .to_string()
    )

    print("\nMissing values:")

    print(
        labelled[
            ["team_1", "team_2", "winner", "toss_winner"]
        ].isna().sum().to_string()
    )

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
