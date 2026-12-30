
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# =====================================================
# CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"

MODEL_FILES = {
    "innings_score": "ipl_innings_score_model.pkl",
    "batter": "ipl_batter_prediction_model.pkl",
    "bowler": "ipl_bowler_prediction_model.pkl",
    "match_winner": "ipl_xgboost_model.pkl",
}


# =====================================================
# APP
# =====================================================

app = FastAPI(
    title="WICKET-IQ API",
    description="AI-Powered Cricket Analytics & Strategy Intelligence",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# LOAD MODELS
# =====================================================

models = {}
model_errors = {}


def load_models():

    for name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        try:

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}"
                )

            models[name] = joblib.load(model_path)

            print(f"[OK] Loaded model: {name}")

        except Exception as error:

            model_errors[name] = str(error)

            print(f"[ERROR] {name}: {error}")


load_models()


# =====================================================
# REQUEST SCHEMA
# =====================================================

class PredictionRequest(BaseModel):

    features: dict = Field(
        ...,
        description="Model input features"
    )


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/")
def home():

    return {
        "project": "WICKET-IQ",
        "status": "running",
        "message": "Cricket Analytics API is online",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "loaded_models": list(models.keys()),
        "failed_models": model_errors,
    }


@app.get("/models")
def available_models():

    return {
        "available_models": list(models.keys()),
        "failed_models": model_errors,
    }


# =====================================================
# GENERIC PREDICTION
# =====================================================

@app.post("/predict/{model_name}")
def predict(
    model_name: str,
    request: PredictionRequest
):

    if model_name not in models:

        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' is not loaded."
        )

    try:

        artifact = models[model_name]

        if not isinstance(artifact, dict):
            raise ValueError(
                "Unexpected model artifact format."
            )

        preprocessor = artifact["preprocessor"]
        model = artifact["model"]
        features = artifact["features"]

        input_df = pd.DataFrame(
            [request.features]
        )

        missing_features = [
            feature
            for feature in features
            if feature not in input_df.columns
        ]

        if missing_features:

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Missing model features",
                    "missing_features": missing_features,
                }
            )

        input_df = input_df[features].copy()

        categorical_features = artifact.get(
            "categorical_features", []
        )

        for column in categorical_features:

            input_df[column] = input_df[column].astype(
                "string"
            )

        processed = preprocessor.transform(input_df)

        prediction = model.predict(processed)

        result = float(prediction[0])

        response = {
            "model": model_name,
            "prediction": round(result, 3),
        }

        # Add probabilities for classification models.
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(processed)[0]

            response["probabilities"] = [
                round(float(value), 4)
                for value in probabilities
            ]

            response["classes"] = [
                str(value)
                for value in model.classes_
            ]

        return response

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================================
# STARTUP MESSAGE
# =====================================================

print("\nWICKET-IQ API INITIALIZED")
print("Loaded models:", list(models.keys()))
