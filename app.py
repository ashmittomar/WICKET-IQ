
from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "multi_competition"
FEATURE_DIR = BASE_DIR / "dataset" / "processed" / "features"

COMPETITIONS = ("IPL", "T20I", "BBL", "WPL")
COMPETITIONS_LOWER = tuple(c.lower() for c in COMPETITIONS)

TASKS = ("match_winner", "innings_score", "batter", "bowler")

MODEL_FILES = {
    c.lower(): {
        "match_winner": f"{c.lower()}_match_winner_model.pkl",
        "innings_score": f"{c.lower()}_innings_score_model.pkl",
        "batter": f"{c.lower()}_batter_prediction_model.pkl",
        "bowler": f"{c.lower()}_bowler_prediction_model.pkl",
    }
    for c in COMPETITIONS
}

DATA_FILES = {
    "match_winner": "{competition}_training_dataset.parquet",
    "innings_score": "{competition}_innings_prediction.parquet",
    "batter": "{competition}_batter_prediction.parquet",
    "bowler": "{competition}_bowler_prediction.parquet",
}

MAX_REQUEST_BYTES = 16 * 1024
RATE_LIMIT_REQUESTS = max(1, int(os.getenv("WICKET_RATE_LIMIT", "30")))
RATE_LIMIT_WINDOW = max(1, int(os.getenv("WICKET_RATE_WINDOW", "60")))

DEBUG = os.getenv("WICKET_DEBUG", "0").strip() == "1"

app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
    JSON_SORT_KEYS=False,
)

logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)


# ============================================================
# RATE LIMITING
# ============================================================

_rate_lock = threading.Lock()
_request_log: dict[str, deque] = defaultdict(deque)


def client_key() -> str:
    # Do not trust arbitrary X-Forwarded-For headers.
    return request.remote_addr or "unknown"


def rate_limit_exceeded() -> bool:
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW
    key = client_key()

    with _rate_lock:
        events = _request_log[key]

        while events and events[0] <= cutoff:
            events.popleft()

        if len(events) >= RATE_LIMIT_REQUESTS:
            return True

        events.append(now)

        if len(_request_log) > 5000:
            stale_keys = [
                ip for ip, values in _request_log.items()
                if not values or values[-1] <= cutoff
            ]
            for ip in stale_keys:
                _request_log.pop(ip, None)

    return False


@app.before_request
def enforce_api_rate_limit():
    if request.path.startswith("/api/") and rate_limit_exceeded():
        response = jsonify({
            "success": False,
            "error": "Too many requests. Please wait and try again.",
        })
        response.status_code = 429
        response.headers["Retry-After"] = str(RATE_LIMIT_WINDOW)
        return response

    return None


# ============================================================
# SECURITY HEADERS
# ============================================================

@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"

    if request.is_secure:
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )

    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"

    return response


# ============================================================
# MODEL AND DATA STORAGE — LAZY LOADING
# ============================================================

# Only the most recently used model and dataset are retained.
# This avoids loading all 16 model artifacts and 16 Parquet files at startup.
MODEL_CACHE_LIMIT = max(1, int(os.getenv("WICKET_MODEL_CACHE", "1")))
DATASET_CACHE_LIMIT = max(1, int(os.getenv("WICKET_DATASET_CACHE", "1")))

models: OrderedDict[tuple[str, str], dict] = OrderedDict()
task_datasets: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()

_model_lock = threading.RLock()
_dataset_lock = threading.RLock()


def load_dataset(path: Path) -> pd.DataFrame:
    """Load one Parquet dataset. Empty frames indicate a missing/unreadable file."""
    if not path.is_file():
        app.logger.warning("Dataset missing: %s", path.name)
        return pd.DataFrame()

    try:
        frame = pd.read_parquet(path)
        app.logger.info("Loaded dataset %s: %s", path.name, frame.shape)
        return frame
    except Exception:
        app.logger.exception("Dataset loading failed: %s", path.name)
        return pd.DataFrame()


def get_model(competition: str, task: str) -> dict:
    """Load and cache a model only when an endpoint needs it."""
    competition = normalize_competition(competition)

    if task not in TASKS:
        raise ValueError("Invalid prediction task.")

    key = (competition, task)

    with _model_lock:
        cached = models.get(key)
        if cached is not None:
            models.move_to_end(key)
            return cached

        filename = MODEL_FILES[competition][task]
        path = MODEL_DIR / filename

        if not path.is_file():
            raise ValueError(
                f"The {competition.upper()} {task.replace('_', ' ')} "
                "model is currently unavailable."
            )

        app.logger.info(
            "Lazy-loading model: %s / %s", competition.upper(), task
        )

        try:
            # Only load trusted artifacts created by this project.
            artifact = joblib.load(path)

            if not isinstance(artifact, dict):
                raise ValueError("Invalid model artifact.")
            if not isinstance(artifact.get("features"), list):
                raise ValueError("Model feature list is missing.")
            if artifact.get("model") is None:
                raise ValueError("Model estimator is missing.")
            if artifact.get("preprocessor") is None:
                raise ValueError("Model preprocessor is missing.")
        except Exception as error:
            app.logger.exception("Could not load model: %s", filename)
            raise ValueError(
                f"The {competition.upper()} {task.replace('_', ' ')} "
                "model could not be loaded."
            ) from error

        models[key] = artifact
        models.move_to_end(key)

        while len(models) > MODEL_CACHE_LIMIT:
            removed_key, _ = models.popitem(last=False)
            app.logger.info("Evicted model from cache: %s", removed_key)

        return artifact


def get_task_data(competition: str, task: str) -> pd.DataFrame:
    """Load and cache one dataset only when an endpoint needs it."""
    competition = normalize_competition(competition)

    if task not in TASKS:
        raise ValueError("Invalid prediction task.")

    key = (competition, task)

    with _dataset_lock:
        cached = task_datasets.get(key)
        if cached is not None:
            task_datasets.move_to_end(key)
            return cached

        filename = DATA_FILES[task].format(competition=competition)
        path = FEATURE_DIR / filename

        app.logger.info(
            "Lazy-loading dataset: %s / %s", competition.upper(), task
        )
        frame = load_dataset(path)

        if frame.empty:
            raise ValueError(
                f"Reference dataset for {competition.upper()} "
                f"{task.replace('_', ' ')} is unavailable."
            )

        task_datasets[key] = frame
        task_datasets.move_to_end(key)

        while len(task_datasets) > DATASET_CACHE_LIMIT:
            removed_key, _ = task_datasets.popitem(last=False)
            app.logger.info("Evicted dataset from cache: %s", removed_key)

        return frame


def available_model_count() -> int:
    """Count model files on disk without loading model objects into RAM."""
    return sum(
        1
        for files in MODEL_FILES.values()
        for filename in files.values()
        if (MODEL_DIR / filename).is_file()
    )


def available_model_status() -> dict[str, dict[str, bool]]:
    """Report model-file availability, not whether models are in RAM."""
    return {
        competition.upper(): {
            task: (MODEL_DIR / filename).is_file()
            for task, filename in files.items()
        }
        for competition, files in MODEL_FILES.items()
    }


# ============================================================
# VALIDATION HELPERS
# ============================================================

def normalize_competition(value: Any) -> str:
    competition = str(value or "").strip().upper()

    if competition not in COMPETITIONS:
        raise ValueError("Choose a valid competition.")

    return competition.lower()


def get_features(artifact: dict) -> list[str]:
    features = artifact.get("features")

    if not isinstance(features, list) or not features:
        raise ValueError("Invalid model feature configuration.")

    return features


def get_payload() -> dict:
    if not request.is_json:
        raise ValueError("Request must use JSON.")

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        raise ValueError("Invalid JSON request.")

    return payload


def required_text(
    payload: dict,
    key: str,
    max_length: int = 160,
) -> str:
    value = payload.get(key)

    if not isinstance(value, str):
        raise ValueError(f"{key.replace('_', ' ').title()} is required.")

    value = value.strip()

    if not value:
        raise ValueError(f"{key.replace('_', ' ').title()} is required.")

    if len(value) > max_length:
        raise ValueError(f"{key.replace('_', ' ').title()} is too long.")

    return value


def required_number(
    payload: dict,
    key: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = payload.get(key)

    if isinstance(value, bool) or value is None:
        raise ValueError(f"{key.replace('_', ' ').title()} is invalid.")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{key.replace('_', ' ').title()} must be numeric."
        )

    if not math.isfinite(number):
        raise ValueError(f"{key.replace('_', ' ').title()} is invalid.")

    if minimum is not None and number < minimum:
        raise ValueError(f"{key.replace('_', ' ').title()} is too small.")

    if maximum is not None and number > maximum:
        raise ValueError(f"{key.replace('_', ' ').title()} is too large.")

    return number


def required_integer(
    payload: dict,
    key: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    number = required_number(payload, key, minimum, maximum)

    if not number.is_integer():
        raise ValueError(
            f"{key.replace('_', ' ').title()} must be a whole number."
        )

    return int(number)


def validate_known_value(
    df: pd.DataFrame,
    column: str,
    value: str,
    label: str | None = None,
) -> str:
    if df.empty or column not in df.columns:
        raise ValueError(
            f"Reference data for {column.replace('_', ' ')} is unavailable."
        )

    known = set(
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    if value not in known:
        raise ValueError(
            f"Choose a valid {label or column.replace('_', ' ')}."
        )

    return value


def build_input_row(artifact: dict, values: dict) -> pd.DataFrame:
    features = get_features(artifact)

    missing = [
        feature for feature in features
        if feature not in values or values[feature] is None
    ]

    if missing:
        raise ValueError(
            "Required model inputs are missing: " + ", ".join(missing)
        )

    return pd.DataFrame(
        [{feature: values[feature] for feature in features}],
        columns=features,
    )


def run_regression(
    competition: str,
    task: str,
    values: dict,
) -> float:
    artifact = get_model(competition, task)
    input_df = build_input_row(artifact, values)

    transformed = artifact["preprocessor"].transform(input_df)
    prediction = float(artifact["model"].predict(transformed)[0])

    if not math.isfinite(prediction):
        raise ValueError("The model returned an invalid prediction.")

    return prediction


# ============================================================
# DROPDOWN OPTIONS
# ============================================================

def options_for(competition: str) -> dict:
    """Build dropdown values while loading only one dataset at a time."""
    collected: dict[str, set[str]] = {
        column: set()
        for column in (
            "team_1", "team_2", "batting_team", "opponent",
            "season", "venue", "city", "batter", "bowler",
        )
    }

    for task in TASKS:
        df = get_task_data(competition, task)

        for column in collected:
            if column not in df.columns:
                continue

            values = (
                df[column]
                .dropna()
                .astype(str)
                .str.strip()
            )
            collected[column].update(
                value for value in values
                if value and value.lower() != "nan"
            )

        # Do not keep references to prior task frames in this function.
        del df

    teams = (
        collected["team_1"]
        | collected["team_2"]
        | collected["batting_team"]
        | collected["opponent"]
    )

    return {
        "success": True,
        "competition": competition.upper(),
        "teams": sorted(teams),
        "seasons": sorted(collected["season"]),
        "venues": sorted(collected["venue"]),
        "cities": sorted(collected["city"]),
        "batters": sorted(collected["batter"]),
        "bowlers": sorted(collected["bowler"]),
        "toss_decisions": ["bat", "field"],
        "innings": ["1", "2"],
    }


# ============================================================
# MATCH WINNER PREDICTION
# ============================================================

def predict_match_winner(
    competition: str,
    payload: dict,
) -> dict:
    df = get_task_data(competition, "match_winner")
    artifact = get_model(competition, "match_winner")

    team_1 = required_text(payload, "team_1")
    team_2 = required_text(payload, "team_2")
    toss_winner = required_text(payload, "toss_winner")
    toss_decision = required_text(payload, "toss_decision").lower()
    season = required_text(payload, "season")
    venue = required_text(payload, "venue")
    city = required_text(payload, "city")

    if team_1 == team_2:
        raise ValueError("Team 1 and Team 2 must be different.")

    if toss_winner not in (team_1, team_2):
        raise ValueError("Toss winner must be one of the selected teams.")

    if toss_decision not in ("bat", "field"):
        raise ValueError("Toss decision must be Bat or Field.")

    for column, value in (
        ("team_1", team_1),
        ("team_2", team_2),
        ("toss_winner", toss_winner),
        ("season", season),
        ("venue", venue),
        ("city", city),
    ):
        validate_known_value(df, column, value)

    values = {
        "team_1": team_1,
        "team_2": team_2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "season": season,
        "venue": venue,
        "city": city,
        "match_type": "T20",
    }

    input_df = build_input_row(artifact, values)
    transformed = artifact["preprocessor"].transform(input_df)
    model = artifact["model"]

    predicted_class = int(model.predict(transformed)[0])
    probabilities = model.predict_proba(transformed)[0]

    class_probabilities = {
        int(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }

    team_1_probability = class_probabilities.get(1, 0.0)
    team_2_probability = class_probabilities.get(0, 0.0)

    return {
        "success": True,
        "competition": competition.upper(),
        "task": "match_winner",
        "team_1": team_1,
        "team_2": team_2,
        "predicted_winner": (
            team_1 if predicted_class == 1 else team_2
        ),
        "team_1_win_probability": round(
            team_1_probability * 100, 2
        ),
        "team_2_win_probability": round(
            team_2_probability * 100, 2
        ),
        "note": (
            "Model-estimated probabilities, not guarantees. "
            "The model uses the supplied toss and match context."
        ),
    }


# ============================================================
# INNINGS SCORE PREDICTION
# ============================================================

def predict_innings_score(
    competition: str,
    payload: dict,
) -> dict:
    df = get_task_data(competition, "innings_score")

    season = required_text(payload, "season")
    venue = required_text(payload, "venue")
    city = required_text(payload, "city")
    batting_team = required_text(payload, "batting_team")

    innings = required_integer(payload, "innings", 1, 2)
    overs_completed = required_integer(
        payload, "overs_completed", 0, 20
    )
    balls_in_over = required_integer(
        payload, "balls_in_over", 0, 5
    )

    if overs_completed == 20 and balls_in_over > 0:
        raise ValueError("An innings cannot exceed 20 overs.")

    legal_balls = overs_completed * 6 + balls_in_over

    if legal_balls == 0:
        raise ValueError("Enter at least one legal ball.")

    runs = required_integer(payload, "runs_so_far", 0, 400)
    wickets = required_integer(payload, "wickets_so_far", 0, 10)
    batter_runs = required_integer(
        payload, "batter_runs_so_far", 0, runs
    )
    extras = required_integer(payload, "extras_so_far", 0, runs)
    fours = required_integer(payload, "fours_so_far", 0, 40)
    sixes = required_integer(payload, "sixes_so_far", 0, 30)
    wides = required_integer(payload, "wides_so_far", 0, 50)
    no_balls = required_integer(payload, "no_balls_so_far", 0, 30)

    if batter_runs + extras != runs:
        raise ValueError(
            "Batter runs plus extras must equal the current score."
        )

    if fours * 4 + sixes * 6 > batter_runs:
        raise ValueError(
            "Boundary runs cannot exceed batter runs."
        )

    if wickets >= 10 and legal_balls < 120:
        # An all-out innings can end before 20 overs.
        balls_remaining = 0
    else:
        balls_remaining = max(0, 120 - legal_balls)

    for column, value in (
        ("season", season),
        ("venue", venue),
        ("city", city),
        ("batting_team", batting_team),
    ):
        validate_known_value(df, column, value)

    current_run_rate = (runs * 6.0) / legal_balls
    wickets_remaining = max(0, 10 - wickets)

    # Do not add wides/no-balls to snapshot_balls without confirming
    # the original feature-generation definition.
    snapshot_balls = legal_balls

    values = {
        "season": season,
        "venue": venue,
        "city": city,
        "batting_team": batting_team,
        "innings": innings,
        "snapshot_balls": snapshot_balls,
        "legal_balls": legal_balls,
        "runs_so_far": runs,
        "wickets_so_far": wickets,
        "batter_runs_so_far": batter_runs,
        "extras_so_far": extras,
        "fours_so_far": fours,
        "sixes_so_far": sixes,
        "wides_so_far": wides,
        "no_balls_so_far": no_balls,
        "current_run_rate": current_run_rate,
        "balls_remaining": balls_remaining,
        "wickets_remaining": wickets_remaining,
    }

    prediction = run_regression(
        competition, "innings_score", values
    )

    return {
        "success": True,
        "competition": competition.upper(),
        "task": "innings_score",
        "prediction": round(prediction, 2),
        "current_score": runs,
        "legal_balls": legal_balls,
        "current_run_rate": round(current_run_rate, 2),
        "note": (
            "Estimated final innings score. The estimate assumes "
            "a standard 20-over T20 innings."
        ),
    }


# ============================================================
# PLAYER HISTORICAL FEATURES
# ============================================================

BATTER_NUMERIC_FEATURES = (
    "previous_innings",
    "previous_matches",
    "historical_runs",
    "historical_balls",
    "historical_average",
    "historical_strike_rate",
    "recent5_average",
    "recent5_strike_rate",
    "recent5_innings",
)

BOWLER_NUMERIC_FEATURES = (
    "previous_innings",
    "previous_matches",
    "historical_wickets",
    "historical_runs_conceded",
    "historical_balls",
    "historical_economy",
    "historical_average",
    "historical_strike_rate",
    "recent5_wickets",
    "recent5_economy",
)


def latest_player_history(
    competition: str,
    role: str,
    player: str,
) -> pd.Series:
    df = get_task_data(competition, role)
    player_column = "batter" if role == "batter" else "bowler"

    if df.empty or player_column not in df.columns:
        raise ValueError("Player history is unavailable.")

    matching = df[
        df[player_column].astype(str).str.strip() == player
    ].copy()

    if matching.empty:
        raise ValueError("Player was not found in this competition.")

    if "match_date" in matching.columns:
        matching["__sort_date"] = pd.to_datetime(
            matching["match_date"],
            errors="coerce",
        )
        matching = matching.sort_values(
            "__sort_date",
            kind="stable",
            na_position="first",
        )

    return matching.iloc[-1]


def player_context(
    competition: str,
    role: str,
    payload: dict,
) -> dict:
    df = get_task_data(competition, role)

    player_column = "batter" if role == "batter" else "bowler"

    player = required_text(payload, player_column)
    batting_team = required_text(payload, "batting_team")
    opponent = required_text(payload, "opponent")
    season = required_text(payload, "season")
    venue = required_text(payload, "venue")
    city = required_text(payload, "city")
    innings = required_integer(payload, "innings", 1, 2)

    if batting_team == opponent:
        raise ValueError("Team and opponent must be different.")

    for column, value in (
        (player_column, player),
        ("batting_team", batting_team),
        ("opponent", opponent),
        ("season", season),
        ("venue", venue),
        ("city", city),
    ):
        validate_known_value(df, column, value)

    history = latest_player_history(
        competition, role, player
    )

    values = {
        "season": season,
        "venue": venue,
        "city": city,
        "batting_team": batting_team,
        "opponent": opponent,
        player_column: player,
        "innings": innings,
    }

    numeric_features = (
        BATTER_NUMERIC_FEATURES
        if role == "batter"
        else BOWLER_NUMERIC_FEATURES
    )

    for feature in numeric_features:
        if feature not in history.index:
            raise ValueError(
                f"Historical feature '{feature}' is unavailable."
            )

        value = pd.to_numeric(
            history[feature], errors="coerce"
        )

        if pd.isna(value) or not math.isfinite(float(value)):
            raise ValueError(
                f"Historical feature '{feature}' is invalid."
            )

        values[feature] = float(value)

    return values


def predict_player(
    competition: str,
    role: str,
    payload: dict,
) -> dict:
    values = player_context(
        competition, role, payload
    )

    prediction = run_regression(
        competition, role, values
    )

    prediction = max(0.0, prediction)

    if role == "batter":
        unit = "runs"
        label = "estimated_runs"
    else:
        unit = "wickets"
        label = "estimated_wickets"

    return {
        "success": True,
        "competition": competition.upper(),
        "task": role,
        "prediction": round(prediction, 2),
        "unit": unit,
        label: round(prediction, 2),
        "note": (
            "Historical player features are taken from the latest "
            "available pre-match record in the dataset. Newer "
            "performances not present in the dataset are not included. "
            "This is a model estimate, not a guarantee."
        ),
    }


# ============================================================
# MAIN ROUTES
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    available = available_model_count()
    loaded: dict[str, list[str]] = {}

    for (competition, task) in models.keys():
        loaded.setdefault(competition.upper(), []).append(task)

    return jsonify({
        "status": "running" if available == 16 else "degraded",
        "application": "WICKET-IQ",
        "competitions": list(COMPETITIONS),
        "loaded_models": loaded,
        "total_models": available,
        "expected_models": 16,
        "loaded_model_count": len(models),
    })


@app.route("/api/models", methods=["GET"])
def model_status():
    return jsonify(available_model_status())


@app.route("/api/competitions", methods=["GET"])
def competitions():
    status = available_model_status()
    return jsonify([
        competition.upper()
        for competition in COMPETITIONS_LOWER
        if any(status[competition.upper()].values())
    ])


@app.route("/api/prediction/options", methods=["GET"])
def prediction_options():
    try:
        competition = normalize_competition(
            request.args.get("competition", "IPL")
        )
        return jsonify(options_for(competition))

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400


@app.route(
    "/api/prediction/schema/<competition>/<task>",
    methods=["GET"],
)
def prediction_schema(competition: str, task: str):
    try:
        artifact = get_model(competition, task)

        return jsonify({
            "success": True,
            "competition": competition.upper(),
            "task": task,
            "features": get_features(artifact),
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400


@app.route(
    "/api/predict/<competition>/<task>",
    methods=["POST"],
)
def predict(competition: str, task: str):
    try:
        competition = normalize_competition(competition)

        if task not in TASKS:
            raise ValueError("Invalid prediction task.")

        payload = get_payload()

        if task == "match_winner":
            result = predict_match_winner(
                competition, payload
            )
        elif task == "innings_score":
            result = predict_innings_score(
                competition, payload
            )
        else:
            result = predict_player(
                competition, task, payload
            )

        return jsonify(result)

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400

    except Exception:
        app.logger.exception("Prediction request failed")
        return jsonify({
            "success": False,
            "error": "Prediction could not be completed. Please try again.",
        }), 500


@app.route("/api/predict/match", methods=["POST"])
def predict_match_legacy():
    try:
        payload = get_payload()
        competition = normalize_competition(
            payload.get("competition", "IPL")
        )

        return jsonify(
            predict_match_winner(competition, payload)
        )

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400

    except Exception:
        app.logger.exception("Legacy prediction failed")
        return jsonify({
            "success": False,
            "error": "Prediction could not be completed.",
        }), 500


# ============================================================
# PLAYER SEARCH AND PROFILE
# ============================================================

@app.route("/api/players", methods=["GET"])
def search_players():
    try:
        competition = normalize_competition(
            request.args.get("competition", "IPL")
        )

        role = request.args.get(
            "role", "batter"
        ).strip().lower()

        if role not in ("batter", "bowler"):
            raise ValueError("Role must be batter or bowler.")

        df = get_task_data(competition, role)
        player_column = "batter" if role == "batter" else "bowler"

        if df.empty or player_column not in df.columns:
            return jsonify({
                "success": False,
                "error": "Player dataset is unavailable.",
            }), 503

        query = request.args.get("q", "").strip().lower()[:80]

        names = (
            df[player_column]
            .dropna()
            .astype(str)
            .str.strip()
            .drop_duplicates()
        )

        if query:
            names = names[
                names.str.lower().str.contains(
                    query, regex=False
                )
            ]

        return jsonify({
            "success": True,
            "competition": competition.upper(),
            "role": role,
            "players": sorted(names.head(100).tolist()),
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400


@app.route("/api/player/<role>/<path:name>", methods=["GET"])
def player_profile(role: str, name: str):
    try:
        competition = normalize_competition(
            request.args.get("competition", "IPL")
        )

        role = role.lower()

        if role not in ("batter", "bowler"):
            raise ValueError("Invalid player role.")

        df = get_task_data(competition, role)

        player_column = "batter" if role == "batter" else "bowler"
        target_column = (
            "runs_scored" if role == "batter"
            else "wickets_taken"
        )

        if player_column not in df.columns:
            raise ValueError("Player data is unavailable.")

        if target_column not in df.columns:
            raise ValueError("Performance data is unavailable.")

        rows = df[
            df[player_column].astype(str).str.casefold()
            == name.strip().casefold()
        ]

        if rows.empty:
            return jsonify({
                "success": False,
                "error": "Player not found.",
            }), 404

        return jsonify({
            "success": True,
            "name": name,
            "role": role,
            "competition": competition.upper(),
            "innings": int(len(rows)),
            "total_performance": float(
                rows[target_column].sum()
            ),
            "average_performance": float(
                rows[target_column].mean()
            ),
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400


@app.route("/api/compare", methods=["GET"])
def compare_players():
    try:
        competition = normalize_competition(
            request.args.get("competition", "IPL")
        )

        role = request.args.get(
            "role", "batter"
        ).lower()

        player1 = request.args.get("player1", "").strip()
        player2 = request.args.get("player2", "").strip()

        if role not in ("batter", "bowler"):
            raise ValueError("Role must be batter or bowler.")

        if not player1 or not player2:
            raise ValueError("Provide both player names.")

        df = get_task_data(competition, role)

        player_column = "batter" if role == "batter" else "bowler"
        target_column = (
            "runs_scored" if role == "batter"
            else "wickets_taken"
        )

        if player_column not in df.columns:
            raise ValueError("Player data is unavailable.")

        if target_column not in df.columns:
            raise ValueError("Performance data is unavailable.")

        def summarize(name: str):
            rows = df[
                df[player_column].astype(str).str.casefold()
                == name.casefold()
            ]

            if rows.empty:
                return None

            return {
                "name": name,
                "innings": int(len(rows)),
                "total_performance": float(
                    rows[target_column].sum()
                ),
                "average_performance": float(
                    rows[target_column].mean()
                ),
            }

        first = summarize(player1)
        second = summarize(player2)

        if first is None or second is None:
            return jsonify({
                "success": False,
                "error": "One or both players were not found.",
            }), 404

        return jsonify({
            "success": True,
            "competition": competition.upper(),
            "role": role,
            "player1": first,
            "player2": second,
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(RequestEntityTooLarge)
def handle_large_request(_error):
    return jsonify({
        "success": False,
        "error": "Request is too large.",
    }), 413


@app.errorhandler(404)
def handle_not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "API endpoint not found.",
        }), 404

    return "Page not found.", 404


@app.errorhandler(405)
def handle_method_not_allowed(_error):
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "Method not allowed.",
        }), 405

    return "Method not allowed.", 405


@app.errorhandler(500)
def handle_internal_error(_error):
    app.logger.exception("Internal server error")

    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "An internal server error occurred.",
        }), 500

    return "Internal server error.", 500


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=DEBUG,
        threaded=True,
    )
