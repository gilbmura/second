"""JAMB Score Prediction API.

Serves the linear regression model selected in
summative/linear_regression/multivariate.ipynb.

Endpoints
    GET  /              service metadata
    GET  /health        liveness probe
    GET  /model-info    which model is live and how it scored
    POST /predict       predict a JAMB score for one student
    POST /retrain       upload new data and retrain the model
    GET  /docs          Swagger UI

Run locally:  uvicorn prediction:app --reload
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from train import (
    DATA_PATH,
    FEATURES,
    MODEL_PATH,
    ORDINAL_MAPS,
    TARGET,
    load_dataset,
    save_bundle,
    train_and_select,
)

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------

_bundle: dict = joblib.load(MODEL_PATH)
_last_retrained_at: str | None = None


def _reload_bundle(new_bundle: dict) -> None:
    """Hot-swap the in-memory model so a retrain takes effect without a restart."""
    global _bundle, _last_retrained_at
    _bundle = new_bundle
    _last_retrained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------
# App and CORS
# --------------------------------------------------------------------------------------

app = FastAPI(
    title="JAMB Score Prediction API",
    description=(
        "Predicts a student's JAMB UTME score (0-400) from their study habits, school "
        "conditions and home support, so counsellors can identify at-risk candidates "
        "before the exam. Model: linear regression trained on 5,000 student records."
    ),
    version="1.0.0",
    contact={"name": "ALU Summative - Regression Analysis"},
)

# CORS reasoning.
#
# WHO IS ALLOWED
#   The only browser clients that legitimately call this API are the Flutter app when it is
#   run in Flutter Web debug mode and the deployed demo front end. Those origins are listed
#   explicitly. A wildcard is not used: this endpoint runs on free hosting with no auth, so
#   an open policy would let any page on the internet drive traffic through it and mine the
#   model's outputs from a victim's browser. The Flutter Android and iOS builds are native
#   HTTP clients, they never send an Origin header, so restricting origins does not affect
#   the mobile app that is graded.
#
# WHAT IS ALLOWED
#   Methods: GET (metadata and docs), POST (predict and retrain) and OPTIONS (the preflight
#   the browser sends automatically). PUT, PATCH and DELETE are refused because the API
#   exposes nothing to update or delete.
#   Headers: Content-Type is needed to post JSON, Accept to negotiate the response. Nothing
#   else is accepted, so a browser cannot smuggle custom auth-looking headers through.
#
# WHAT IS RESTRICTED
#   allow_credentials is False. The API is stateless and uses no cookies or sessions, so
#   allowing credentials would only widen the attack surface. It is also incompatible with
#   any future wildcard origin under the CORS spec.
ALLOWED_ORIGINS = [
    "http://localhost:8080",       # flutter run -d chrome (default debug port)
    "http://127.0.0.1:8080",
    "http://localhost:3000",       # local web front end
    "https://jamb-predictor.onrender.com",  # deployed demo front end
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^http://localhost:\d+$",  # Flutter picks a random debug port
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    allow_credentials=False,
    max_age=600,
)


# --------------------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------------------


class StudentFeatures(BaseModel):
    """One student's learning conditions. Every field is typed and range-constrained."""

    Study_Hours_Per_Week: int = Field(
        ..., ge=0, le=60, description="Hours spent studying per week (0-60)", examples=[22]
    )
    Attendance_Rate: float = Field(
        ..., ge=0, le=100, description="Percentage of classes attended (0-100)", examples=[78]
    )
    Teacher_Quality: int = Field(
        ..., ge=1, le=5, description="Teacher quality rating, 1 = poor, 5 = excellent", examples=[4]
    )
    Distance_To_School: float = Field(
        ..., ge=0, le=50, description="Distance from home to school in km (0-50)", examples=[12.4]
    )
    Assignments_Completed: int = Field(
        ..., ge=0, le=10, description="Assignments completed in the term (0-10)", examples=[2]
    )
    School_Type: Literal["Public", "Private"] = Field(..., examples=["Public"])
    School_Location: Literal["Rural", "Urban"] = Field(..., examples=["Urban"])
    Extra_Tutorials: Literal["Yes", "No"] = Field(
        ..., description="Attends extra tutorials", examples=["Yes"]
    )
    Access_To_Learning_Materials: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    Parent_Involvement: Literal["Low", "Medium", "High"] = Field(..., examples=["High"])
    IT_Knowledge: Literal["Low", "Medium", "High"] = Field(..., examples=["Medium"])
    Socioeconomic_Status: Literal["Low", "Medium", "High"] = Field(..., examples=["Low"])
    Parent_Education_Level: Literal["None", "Primary", "Secondary", "Tertiary"] = Field(
        ..., description="Highest education level reached by a parent", examples=["Tertiary"]
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "Study_Hours_Per_Week": 22,
                "Attendance_Rate": 78,
                "Teacher_Quality": 4,
                "Distance_To_School": 12.4,
                "Assignments_Completed": 2,
                "School_Type": "Public",
                "School_Location": "Urban",
                "Extra_Tutorials": "Yes",
                "Access_To_Learning_Materials": "Yes",
                "Parent_Involvement": "High",
                "IT_Knowledge": "Medium",
                "Socioeconomic_Status": "Low",
                "Parent_Education_Level": "Tertiary",
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_jamb_score: float = Field(..., description="Predicted score on the 0-400 JAMB scale")
    band: str = Field(..., description="Plain-language risk band for a counsellor")
    typical_error: float = Field(..., description="Test RMSE of the live model, in JAMB points")
    model_used: str


class ModelInfo(BaseModel):
    model_name: str
    features: list[str]
    n_features: int
    test_rmse: float
    test_r2: float
    n_training_rows: int | None = None
    last_retrained_at: str | None = None


class RetrainMetrics(BaseModel):
    model: str
    train_rmse: float
    test_rmse: float
    test_mae: float
    test_r2: float


class RetrainResponse(BaseModel):
    status: str
    rows_received: int
    rows_in_training_set: int
    previous_model: str
    previous_test_rmse: float
    new_model: str
    new_test_rmse: float
    adopted: bool
    leaderboard: list[RetrainMetrics]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _band(score: float) -> str:
    if score < 150:
        return "At risk - below the typical cut-off, needs intervention now"
    if score < 200:
        return "Borderline - likely to pass but not competitive for selective courses"
    if score < 250:
        return "On track - competitive for most courses"
    return "Strong - competitive for highly selective courses"


def _to_vector(payload: StudentFeatures) -> np.ndarray:
    raw = payload.model_dump()
    row = []
    for feature in _bundle["features"]:
        value = raw[feature]
        mapping = _bundle["ordinal_maps"].get(feature)
        if mapping is not None and isinstance(value, str):
            value = mapping[value]
        row.append(float(value))
    return _bundle["scaler"].transform(np.array(row, dtype=float).reshape(1, -1))


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Service"])
def health():
    return {"status": "ok", "model_loaded": True, "model": _bundle["model_name"]}


@app.get("/model-info", response_model=ModelInfo, tags=["Service"])
def model_info():
    """Report which model is currently serving predictions and how it scored."""
    return ModelInfo(
        model_name=_bundle["model_name"],
        features=_bundle["features"],
        n_features=len(_bundle["features"]),
        test_rmse=round(_bundle["test_rmse"], 3),
        test_r2=round(_bundle["test_r2"], 4),
        n_training_rows=_bundle.get("n_training_rows"),
        last_retrained_at=_last_retrained_at,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: StudentFeatures):
    """Predict a JAMB score for one student.

    Out-of-range or wrongly typed values are rejected by Pydantic with HTTP 422 before
    they ever reach the model.
    """
    try:
        scaled = _to_vector(payload)
        raw_prediction = float(_bundle["model"].predict(scaled)[0])
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    low, high = _bundle["target_range"]
    score = float(np.clip(raw_prediction, low, high))
    return PredictionResponse(
        predicted_jamb_score=round(score, 2),
        band=_band(score),
        typical_error=round(_bundle["test_rmse"], 2),
        model_used=_bundle["model_name"],
    )


@app.post("/retrain", response_model=RetrainResponse, tags=["Maintenance"])
async def retrain(
    file: UploadFile = File(..., description="CSV of new records, same columns as the training data"),
    mode: Literal["append", "replace"] = Query(
        "append",
        description="append: add the upload to the existing data. replace: train on the upload alone.",
    ),
    adopt_only_if_better: bool = Query(
        True,
        description="Keep the new model only if its test RMSE beats the model currently serving.",
    ),
):
    """Retrain the model on newly uploaded data and hot-swap it if it is better.

    The whole selection pipeline from the notebook is rerun (SGD linear regression, OLS
    linear regression, decision tree, random forest) and the lowest test RMSE wins, so a
    retrain can also change which family of model is serving. On success the new model is
    written to disk and loaded into memory immediately, with no redeploy.
    """
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload must be a .csv file")

    contents = await file.read()
    try:
        incoming = pd.read_csv(
            io.BytesIO(contents), keep_default_na=False, na_values=["", "NA", "NaN"]
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse the CSV: {exc}") from exc

    required = set(FEATURES + [TARGET])
    missing = required - set(incoming.columns)
    if missing:
        raise HTTPException(
            status_code=422, detail=f"CSV is missing required columns: {sorted(missing)}"
        )
    if len(incoming) < 50:
        raise HTTPException(
            status_code=422,
            detail="Need at least 50 rows to retrain; fewer would give an unreliable test split.",
        )

    for column, mapping in ORDINAL_MAPS.items():
        unknown = set(incoming[column].astype(str).unique()) - set(mapping)
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown categories in {column}: {sorted(unknown)}. Allowed: {list(mapping)}",
            )

    incoming = incoming[FEATURES + [TARGET]]
    if mode == "append":
        existing = load_dataset()[FEATURES + [TARGET]]
        training_df = pd.concat([existing, incoming], ignore_index=True)
    else:
        training_df = incoming

    try:
        new_bundle, leaderboard = train_and_select(training_df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    previous_name = _bundle["model_name"]
    previous_rmse = float(_bundle["test_rmse"])
    improved = new_bundle["test_rmse"] < previous_rmse
    adopted = improved or not adopt_only_if_better

    if adopted:
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        training_df.to_csv(DATA_PATH, index=False)  # new data becomes the training baseline
        save_bundle(new_bundle, MODEL_PATH)
        _reload_bundle(new_bundle)

    return RetrainResponse(
        status="model updated" if adopted else "model kept, retrained candidate was not better",
        rows_received=int(len(incoming)),
        rows_in_training_set=int(len(training_df)),
        previous_model=previous_name,
        previous_test_rmse=round(previous_rmse, 3),
        new_model=new_bundle["model_name"],
        new_test_rmse=round(new_bundle["test_rmse"], 3),
        adopted=adopted,
        leaderboard=[
            RetrainMetrics(
                model=row["model"],
                train_rmse=round(row["train_rmse"], 3),
                test_rmse=round(row["test_rmse"], 3),
                test_mae=round(row["test_mae"], 3),
                test_r2=round(row["test_r2"], 4),
            )
            for row in leaderboard
        ],
    )
