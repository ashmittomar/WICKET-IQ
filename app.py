
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
import math

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FEATURE_DIR = BASE_DIR / "dataset" / "processed" / "features"

# =========================================================
# MODEL LOADING
# =========================================================

MODEL_FILES = {
    "match_winner": "ipl_xgboost_model.pkl",
    "innings_score": "ipl_innings_score_model.pkl",
    "batter": "ipl_batter_prediction_model.pkl",
    "bowler": "ipl_bowler_prediction_model.pkl"
}

models = {}

for name, filename in MODEL_FILES.items():
    path = MODEL_DIR / filename

    try:
        if path.exists():
            models[name] = joblib.load(path)
            print(f"[OK] Loaded model: {name}")
        else:
            print(f"[MISSING] Model: {filename}")
    except Exception as error:
        print(f"[ERROR] Loading {name}: {error}")


# =========================================================
# DATASET LOADING
# =========================================================

def load_dataset(filename):

    path = FEATURE_DIR / filename

    if not path.exists():
        print(f"[MISSING] Dataset: {filename}")
        return pd.DataFrame()

    try:
        df = pd.read_parquet(path)
        print(f"[OK] Loaded {filename}: {df.shape}")
        return df

    except Exception as error:
        print(f"[ERROR] Loading {filename}: {error}")
        return pd.DataFrame()


batters_df = load_dataset("batter_features.parquet")
bowlers_df = load_dataset("bowler_features.parquet")
teams_df = load_dataset("team_features.parquet")
matches_df = load_dataset("match_features.parquet")

team_form_df = load_dataset("ipl_team_form_features.parquet")

if not team_form_df.empty:
    team_form_df["match_date"] = pd.to_datetime(
        team_form_df["match_date"],
        errors="coerce"
    )

    team_form_df = team_form_df.dropna(
        subset=["match_date", "team_1", "team_2", "winner"]
    ).copy()

    team_form_df = team_form_df.sort_values("match_date")


# =========================================================
# HELPERS
# =========================================================

def clean_value(value):

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None

    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    return value


def record_to_dict(record):

    return {
        key: clean_value(value)
        for key, value in record.items()
    }


def get_player_dataset(role):

    if role == "batter":
        return batters_df

    if role == "bowler":
        return bowlers_df

    return None


def normalize_team_name(name):
    return str(name).strip()


# =========================================================
# HISTORICAL TEAM STATISTICS
# =========================================================

def get_team_history(team, venue, cutoff_date):

    """
    Return historical statistics using matches strictly before
    the selected match date.

    Historical rows are used only as prior information.
    """

    if team_form_df.empty:
        raise ValueError("IPL team-form dataset is unavailable.")

    history = team_form_df[
        team_form_df["match_date"] < cutoff_date
    ].copy()

    team = normalize_team_name(team)

    team_matches = history[
        (history["team_1"] == team) |
        (history["team_2"] == team)
    ].copy()

    if team_matches.empty:

        return {
            "recent5_win_rate": 0.5,
            "historical_win_rate": 0.5,
            "venue_win_rate": 0.5,
            "rest_days": np.nan,
            "previous_matches": 0
        }

    team_matches["team_won"] = (
        team_matches["winner"] == team
    ).astype(int)

    team_matches = team_matches.sort_values("match_date")

    recent = team_matches.tail(5)

    recent5_win_rate = float(recent["team_won"].mean())

    historical_win_rate = float(
        team_matches["team_won"].mean()
    )

    venue_matches = team_matches[
        team_matches["venue"].astype(str).str.strip()
        == str(venue).strip()
    ]

    venue_win_rate = (
        float(venue_matches["team_won"].mean())
        if len(venue_matches) > 0
        else 0.5
    )

    last_match_date = team_matches["match_date"].max()

    rest_days = (
        cutoff_date - last_match_date
    ).days

    return {
        "recent5_win_rate": recent5_win_rate,
        "historical_win_rate": historical_win_rate,
        "venue_win_rate": venue_win_rate,
        "rest_days": float(max(rest_days, 0)),
        "previous_matches": int(len(team_matches))
    }


def get_head_to_head(team_1, team_2, cutoff_date):

    history = team_form_df[
        team_form_df["match_date"] < cutoff_date
    ]

    meetings = history[
        (
            (history["team_1"] == team_1) &
            (history["team_2"] == team_2)
        ) |
        (
            (history["team_1"] == team_2) &
            (history["team_2"] == team_1)
        )
    ]

    if meetings.empty:
        return 0.5, 0

    team_1_wins = int(
        (meetings["winner"] == team_1).sum()
    )

    return (
        team_1_wins / len(meetings),
        int(len(meetings))
    )


# =========================================================
# BUILD MATCH PREDICTION FEATURES
# =========================================================

def build_prediction_features(payload):

    if team_form_df.empty:
        raise ValueError("Team-form dataset unavailable.")

    team_1 = normalize_team_name(payload["team_1"])
    team_2 = normalize_team_name(payload["team_2"])

    venue = str(payload["venue"]).strip()
    city = str(payload["city"]).strip()

    season = str(payload["season"]).strip()

    toss_winner = normalize_team_name(
        payload.get("toss_winner", team_1)
    )

    toss_decision = str(
        payload.get("toss_decision", "field")
    ).strip().lower()

    if toss_decision not in ("bat", "field"):
        raise ValueError("Toss decision must be bat or field.")

    if team_1 == team_2:
        raise ValueError("Please select two different teams.")

    if toss_winner not in (team_1, team_2):
        raise ValueError("Toss winner must be one of the selected teams.")

    # Historical data for the selected season must not include
    # results from that season.
    try:
        season_year = int(season[:4])
    except ValueError:
        raise ValueError("Invalid season format.")

    cutoff_date = pd.Timestamp(
        datetime(season_year, 1, 1)
    )

    history = team_form_df[
        team_form_df["match_date"] < cutoff_date
    ]

    known_teams = set(history["team_1"].dropna())
    known_teams.update(history["team_2"].dropna())

    if team_1 not in known_teams:
        raise ValueError(
            f"No historical IPL records found for {team_1}."
        )

    if team_2 not in known_teams:
        raise ValueError(
            f"No historical IPL records found for {team_2}."
        )

    stats_1 = get_team_history(
        team_1, venue, cutoff_date
    )

    stats_2 = get_team_history(
        team_2, venue, cutoff_date
    )

    h2h_rate, h2h_matches = get_head_to_head(
        team_1, team_2, cutoff_date
    )

    features = {

        # Categorical features
        "team_1": team_1,
        "team_2": team_2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "season": season,
        "venue": venue,
        "city": city,
        "match_type": "T20",

        # Numeric features
        "team_1_recent5_win_rate":
            stats_1["recent5_win_rate"],

        "team_2_recent5_win_rate":
            stats_2["recent5_win_rate"],

        "team_1_historical_win_rate":
            stats_1["historical_win_rate"],

        "team_2_historical_win_rate":
            stats_2["historical_win_rate"],

        "team_1_venue_win_rate":
            stats_1["venue_win_rate"],

        "team_2_venue_win_rate":
            stats_2["venue_win_rate"],

        "team_1_rest_days":
            stats_1["rest_days"],

        "team_2_rest_days":
            stats_2["rest_days"],

        "team_1_h2h_win_rate":
            h2h_rate,

        "team_1_previous_matches":
            stats_1["previous_matches"],

        "team_2_previous_matches":
            stats_2["previous_matches"],

        "h2h_previous_matches":
            h2h_matches,

        "team_1_previous_venue_matches":
            int(
                history[
                    (
                        (history["team_1"] == team_1) |
                        (history["team_2"] == team_1)
                    ) &
                    (history["venue"].astype(str).str.strip() == venue)
                ].shape[0]
            ),

        "team_2_previous_venue_matches":
            int(
                history[
                    (
                        (history["team_1"] == team_2) |
                        (history["team_2"] == team_2)
                    ) &
                    (history["venue"].astype(str).str.strip() == venue)
                ].shape[0]
            )
    }

    return features


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health")
def health():

    return jsonify({
        "status": "running",
        "application": "WICKET-IQ",
        "loaded_models": list(models.keys()),
        "total_models": len(models)
    })


@app.route("/api/models")
def model_status():

    return jsonify({
        name: name in models
        for name in MODEL_FILES
    })


# =========================================================
# COMPETITIONS
# =========================================================

@app.route("/api/competitions")
def competitions():

    values = set()

    for df in [batters_df, bowlers_df, teams_df]:

        if not df.empty and "competition" in df.columns:
            values.update(df["competition"].dropna().unique())

    return jsonify(sorted(values))


# =========================================================
# MATCH PREDICTION OPTIONS
# =========================================================

@app.route("/api/prediction/options")
def prediction_options():

    if team_form_df.empty:
        return jsonify({
            "error": "Team-form dataset unavailable."
        }), 503

    # The current winner model is IPL-only.
    teams = sorted(
        set(team_form_df["team_1"].dropna()) |
        set(team_form_df["team_2"].dropna())
    )

    venues = sorted(
        team_form_df["venue"].dropna().unique().tolist()
    )

    cities = sorted(
        team_form_df["city"].dropna().unique().tolist()
    )

    seasons = sorted(
        team_form_df["season"].dropna().astype(str).unique().tolist()
    )

    return jsonify({
        "competitions": ["IPL"],
        "teams": teams,
        "venues": venues,
        "cities": cities,
        "seasons": seasons,
        "toss_decisions": ["bat", "field"],
        "model_competition": "IPL"
    })


# =========================================================
# MATCH WINNER PREDICTION
# =========================================================

@app.route("/api/predict/match", methods=["POST"])
def predict_match():

    if "match_winner" not in models:
        return jsonify({
            "error": "Match winner model is unavailable."
        }), 503

    payload = request.get_json(silent=True) or {}

    required = [
        "team_1",
        "team_2",
        "season",
        "venue",
        "city",
        "toss_winner",
        "toss_decision"
    ]

    missing = [
        field for field in required
        if not str(payload.get(field, "")).strip()
    ]

    if missing:
        return jsonify({
            "error": "Missing required fields.",
            "missing_fields": missing
        }), 400

    try:

        artifact = models["match_winner"]

        features = build_prediction_features(payload)

        feature_columns = artifact["features"]

        input_df = pd.DataFrame(
            [features],
            columns=feature_columns
        )

        transformed = artifact["preprocessor"].transform(
            input_df
        )

        classifier = artifact["model"]

        probabilities = classifier.predict_proba(transformed)[0]

        class_probabilities = {
            int(label): float(probability)
            for label, probability in zip(
                classifier.classes_,
                probabilities
            )
        }

        # Training script confirms:
        # 1 = Team 1 wins
        # 0 = Team 2 wins

        team_1_probability = class_probabilities[1]
        team_2_probability = class_probabilities[0]

        predicted_class = int(
            classifier.predict(transformed)[0]
        )

        predicted_winner = (
            features["team_1"]
            if predicted_class == 1
            else features["team_2"]
        )

        return jsonify({

            "success": True,

            "competition": "IPL",

            "team_1": features["team_1"],
            "team_2": features["team_2"],

            "team_1_win_probability": round(
                team_1_probability * 100, 2
            ),

            "team_2_win_probability": round(
                team_2_probability * 100, 2
            ),

            "predicted_winner": predicted_winner,

            "model": "XGBoost",

            "model_accuracy": 53.85,

            "historical_features": {

                "team_1_recent5_win_rate":
                    round(features["team_1_recent5_win_rate"], 3),

                "team_2_recent5_win_rate":
                    round(features["team_2_recent5_win_rate"], 3),

                "team_1_historical_win_rate":
                    round(features["team_1_historical_win_rate"], 3),

                "team_2_historical_win_rate":
                    round(features["team_2_historical_win_rate"], 3),

                "head_to_head_matches":
                    features["h2h_previous_matches"]

            },

            "note": (
                "Probabilities are model estimates, not guarantees. "
                "This model was trained and evaluated on historical IPL data."
            )

        })

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:

        app.logger.exception("Match prediction failed")

        return jsonify({
            "error": "Prediction failed. Check backend logs.",
            "details": str(error)
        }), 500


# =========================================================
# PLAYER SEARCH
# =========================================================

@app.route("/api/players")
def search_players():

    role = request.args.get("role", "batter").lower()
    competition = request.args.get("competition", "IPL").upper()
    query = request.args.get("q", "").strip().lower()

    df = get_player_dataset(role)

    if df is None:
        return jsonify({"error": "Invalid player role"}), 400

    if df.empty:
        return jsonify({"error": "Player dataset unavailable"}), 503

    filtered = df[
        df["competition"].str.upper() == competition
    ]

    name_column = "batter" if role == "batter" else "bowler"

    if query:

        filtered = filtered[
            filtered[name_column].str.lower().str.contains(
                query, regex=False, na=False
            )
        ]

    sort_column = (
        "total_runs" if role == "batter" else "wickets"
    )

    filtered = filtered.sort_values(
        sort_column,
        ascending=False
    )

    results = [
        record_to_dict(row)
        for _, row in filtered.head(50).iterrows()
    ]

    return jsonify({
        "role": role,
        "competition": competition,
        "count": len(filtered),
        "players": results
    })


# =========================================================
# PLAYER PROFILE
# =========================================================

@app.route("/api/player/<role>/<path:name>")
def player_profile(role, name):

    role = role.lower()
    competition = request.args.get("competition", "IPL").upper()

    df = get_player_dataset(role)

    if df is None:
        return jsonify({"error": "Invalid player role"}), 400

    if df.empty:
        return jsonify({"error": "Player dataset unavailable"}), 503

    name_column = "batter" if role == "batter" else "bowler"

    result = df[
        (df["competition"].str.upper() == competition) &
        (df[name_column].str.lower() == name.lower())
    ]

    if result.empty:
        return jsonify({"error": "Player not found"}), 404

    return jsonify(record_to_dict(result.iloc[0]))


# =========================================================
# PLAYER COMPARISON
# =========================================================

@app.route("/api/compare")
def compare_players():

    role = request.args.get("role", "batter").lower()
    competition = request.args.get("competition", "IPL").upper()

    player1 = request.args.get("player1", "").strip()
    player2 = request.args.get("player2", "").strip()

    df = get_player_dataset(role)

    if df is None:
        return jsonify({"error": "Invalid player role"}), 400

    if df.empty:
        return jsonify({"error": "Player dataset unavailable"}), 503

    name_column = "batter" if role == "batter" else "bowler"

    filtered = df[
        df["competition"].str.upper() == competition
    ]

    first = filtered[
        filtered[name_column].str.lower() == player1.lower()
    ]

    second = filtered[
        filtered[name_column].str.lower() == player2.lower()
    ]

    if first.empty or second.empty:
        return jsonify({"error": "One or both players not found"}), 404

    return jsonify({
        "role": role,
        "competition": competition,
        "player1": record_to_dict(first.iloc[0]),
        "player2": record_to_dict(second.iloc[0])
    })


# =========================================================
# TEAM ANALYTICS
# =========================================================

@app.route("/api/teams")
def team_analytics():

    if teams_df.empty:
        return jsonify({"error": "Team dataset unavailable"}), 503

    competition = request.args.get("competition", "IPL").upper()

    filtered = teams_df[
        teams_df["competition"].str.upper() == competition
    ]

    filtered = filtered.sort_values(
        "average_score",
        ascending=False
    )

    return jsonify([
        record_to_dict(row)
        for _, row in filtered.iterrows()
    ])


# =========================================================
# MATCH DATA
# =========================================================

@app.route("/api/matches")
def match_analytics():

    if matches_df.empty:
        return jsonify({"error": "Match dataset unavailable"}), 503

    competition = request.args.get("competition", "IPL").upper()

    filtered = matches_df[
        matches_df["competition"].str.upper() == competition
    ]

    return jsonify({
        "competition": competition,
        "total_matches": len(filtered),
        "matches": [
            record_to_dict(row)
            for _, row in filtered.head(100).iterrows()
        ]
    })


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
