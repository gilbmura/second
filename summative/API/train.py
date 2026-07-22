"""Training routine shared by the notebook and the /retrain endpoint.

Keeping the pipeline in one place means a model retrained through the API is built
exactly the same way as the model that was selected in multivariate.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
DATA_PATH = BASE_DIR / "data" / "jamb_exam_results.csv"

TARGET = "JAMB_Score"
DROP_COLS = ["Student_ID", "Age", "Gender"]
RANDOM_STATE = 42

ORDINAL_MAPS: dict[str, dict[str, int]] = {
    "School_Type": {"Public": 0, "Private": 1},
    "School_Location": {"Rural": 0, "Urban": 1},
    "Extra_Tutorials": {"No": 0, "Yes": 1},
    "Access_To_Learning_Materials": {"No": 0, "Yes": 1},
    "Parent_Involvement": {"Low": 0, "Medium": 1, "High": 2},
    "IT_Knowledge": {"Low": 0, "Medium": 1, "High": 2},
    "Socioeconomic_Status": {"Low": 0, "Medium": 1, "High": 2},
    "Parent_Education_Level": {"None": 0, "Primary": 1, "Secondary": 2, "Tertiary": 3},
}

FEATURES = [
    "Study_Hours_Per_Week",
    "Attendance_Rate",
    "Teacher_Quality",
    "Distance_To_School",
    "School_Type",
    "School_Location",
    "Extra_Tutorials",
    "Access_To_Learning_Materials",
    "Parent_Involvement",
    "IT_Knowledge",
    "Socioeconomic_Status",
    "Parent_Education_Level",
    "Assignments_Completed",
]


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the CSV, keeping 'None' in Parent_Education_Level as a real category."""
    return pd.read_csv(path, keep_default_na=False, na_values=["", "NA", "NaN"])


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the ordinal encodings decided during feature engineering."""
    out = df.copy()
    for column, mapping in ORDINAL_MAPS.items():
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].map(mapping)
        if out[column].isna().any():
            bad = df.loc[out[column].isna(), column].unique().tolist()
            raise ValueError(f"Unknown category in {column}: {bad}")
        out[column] = out[column].astype(int)
    return out


def train_and_select(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Train four models, pick the one with the lowest test RMSE, return the bundle."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = encode(df[FEATURES + [TARGET]])
    X = data[FEATURES].to_numpy(dtype=float)
    y = data[TARGET].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    candidates = {
        "Linear Regression (OLS)": LinearRegression(),
        "Linear Regression (SGD)": SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=1e-4,
            max_iter=2000,
            tol=1e-4,
            learning_rate="invscaling",
            eta0=0.01,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=20,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    metrics: list[dict] = []
    fitted: dict[str, object] = {}
    for name, model in candidates.items():
        model.fit(X_train_s, y_train)
        fitted[name] = model
        pred = model.predict(X_test_s)
        metrics.append(
            {
                "model": name,
                "train_rmse": float(np.sqrt(mean_squared_error(y_train, model.predict(X_train_s)))),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                "test_mae": float(mean_absolute_error(y_test, pred)),
                "test_r2": float(r2_score(y_test, pred)),
            }
        )

    metrics.sort(key=lambda m: m["test_rmse"])
    best = metrics[0]
    bundle = {
        "model": fitted[best["model"]],
        "scaler": scaler,
        "features": FEATURES,
        "ordinal_maps": ORDINAL_MAPS,
        "model_name": best["model"],
        "test_rmse": best["test_rmse"],
        "test_r2": best["test_r2"],
        "target": TARGET,
        "target_range": [0.0, 400.0],
        "n_training_rows": int(len(df)),
    }
    return bundle, metrics


def save_bundle(bundle: dict, path: Path | str = MODEL_PATH) -> None:
    joblib.dump(bundle, path)


if __name__ == "__main__":
    bundle, metrics = train_and_select(load_dataset())
    save_bundle(bundle)
    for row in metrics:
        print(f"{row['model']:<26} test RMSE {row['test_rmse']:.3f}  R2 {row['test_r2']:.3f}")
    print(f"\nSaved best model: {bundle['model_name']}")
