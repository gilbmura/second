"""Prediction helper for the JAMB score model.

Loads the model saved by multivariate.ipynb and turns one raw student record into a
predicted JAMB score. The FastAPI service in Task 2 imports predict_jamb_score() from here.

Run directly for a demo:
    python predict.py
"""

from pathlib import Path

import joblib
import numpy as np

BUNDLE_PATH = Path(__file__).with_name("best_model.pkl")
_bundle = joblib.load(BUNDLE_PATH)

MODEL = _bundle["model"]
SCALER = _bundle["scaler"]
FEATURES = _bundle["features"]
ORDINAL_MAPS = _bundle["ordinal_maps"]
TARGET_MIN, TARGET_MAX = _bundle["target_range"]


def predict_jamb_score(record: dict) -> float:
    """Predict a JAMB score (0-400) from one student's raw record.

    Categorical fields accept either the human-readable label ("High", "Yes",
    "Private") or the already-encoded integer.
    """
    missing = [f for f in FEATURES if f not in record]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    row = []
    for feature in FEATURES:
        value = record[feature]
        mapping = ORDINAL_MAPS.get(feature)
        if mapping is not None and isinstance(value, str):
            if value not in mapping:
                raise ValueError(
                    f"{feature} must be one of {list(mapping)}, got {value!r}"
                )
            value = mapping[value]
        row.append(float(value))

    scaled = SCALER.transform(np.array(row, dtype=float).reshape(1, -1))
    prediction = float(MODEL.predict(scaled)[0])
    return float(np.clip(prediction, TARGET_MIN, TARGET_MAX))


if __name__ == "__main__":
    example = {
        "Study_Hours_Per_Week": 22,
        "Attendance_Rate": 78,
        "Teacher_Quality": 4,
        "Distance_To_School": 12.4,
        "School_Type": "Public",
        "School_Location": "Urban",
        "Extra_Tutorials": "Yes",
        "Access_To_Learning_Materials": "Yes",
        "Parent_Involvement": "High",
        "IT_Knowledge": "Medium",
        "Socioeconomic_Status": "Low",
        "Parent_Education_Level": "Tertiary",
        "Assignments_Completed": 2,
    }
    print(f"Model in use: {_bundle['model_name']} (test RMSE {_bundle['test_rmse']:.2f})")
    print(f"Predicted JAMB score: {predict_jamb_score(example):.2f}")
