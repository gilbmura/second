# JAMB Score Prediction

## Mission and Problem

Nigerian students sit one national exam, the JAMB UTME, and it decides university entry.
Schools only learn who fell short after results are published, when it is too late to help.
This project predicts a candidate's JAMB score from their learning conditions and study habits.
Counsellors can then flag at-risk students months early and act on the strongest lever.

## Dataset

**Source:** Kaggle, "JAMB Exam Results" (`jamb_exam_results.csv`)
**Size:** 5,000 student records, 17 columns.
**Content:** numeric study behaviour (weekly study hours, attendance rate, assignments completed,
distance to school), an ordinal teacher-quality rating, and categorical school and home variables
(school type and location, extra tutorials, access to learning materials, parental involvement,
IT knowledge, socioeconomic status, parent education level).
**Target:** `JAMB_Score`, continuous, 0-400.

Visualisations in `summative/linear_regression/multivariate.ipynb`: correlation heatmap of the
numeric variables, target and study-hour distributions, regression scatter plots of the score
against study hours, attendance and distance, and boxplots of the score by each categorical
variable.

## Public API

| | |
|---|---|
| Swagger UI | `https://second-iw3h.onrender.com/docs` |
| Prediction endpoint | `POST https://second-iw3h.onrender.com/predict` |
| Retraining endpoint | `POST https://second-iw3h.onrender.com/retrain` |
| Model info | `GET https://second-iw3h.onrender.com/model-info` |

Example request body:

```json
{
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
  "Parent_Education_Level": "Tertiary"
}
```

Response:

```json
{
  "predicted_jamb_score": 195.4,
  "band": "Borderline - likely to pass but not competitive for selective courses",
  "typical_error": 39.14,
  "model_used": "Linear Regression (OLS)"
}
```

## Video demo

_YouTube link to be added after recording (max 7 minutes)._

## Model results

Trained on 4,000 rows, evaluated on a held-out 1,000 rows. Ranked on test RMSE, in JAMB points.

| Model | Train RMSE | Test RMSE | Test MAE | Test R2 |
|---|---|---|---|---|
| **Linear Regression (OLS)** | 38.50 | **39.14** | 31.51 | 0.365 |
| Linear Regression (SGD) | 38.51 | 39.18 | 31.57 | 0.364 |
| Random Forest | 30.32 | 40.04 | 32.41 | 0.336 |
| Decision Tree | 39.86 | 42.46 | 34.55 | 0.253 |
| Baseline (mean) | 47.22 | 49.14 | 40.66 | -0.001 |

The linear models win because the relationships in this dataset are close to additive and linear.
The random forest fits the training set far better (RMSE 30.3) but generalises worse, the classic
overfitting signature. The saved model is the OLS linear regression, stored together with its
`StandardScaler` and its categorical encoding maps in `best_model.pkl`.

## Input variables and constraints

The same rules are enforced by Pydantic in the API and validated in the Flutter app.

| Variable | Type | Constraint |
|---|---|---|
| Study_Hours_Per_Week | int | 0 to 60 |
| Attendance_Rate | float | 0 to 100 |
| Teacher_Quality | int | 1 to 5 |
| Distance_To_School | float | 0 to 50 |
| Assignments_Completed | int | 0 to 10 |
| School_Type | str | Public, Private |
| School_Location | str | Rural, Urban |
| Extra_Tutorials | str | Yes, No |
| Access_To_Learning_Materials | str | Yes, No |
| Parent_Involvement | str | Low, Medium, High |
| IT_Knowledge | str | Low, Medium, High |
| Socioeconomic_Status | str | Low, Medium, High |
| Parent_Education_Level | str | None, Primary, Secondary, Tertiary |

## CORS configuration and its reasoning

Configured explicitly in `summative/API/prediction.py`, not with blanket wildcards.

* **Origins:** a strict explicit list, ports 8080 and 3000 on `localhost`/`127.0.0.1` only.
  No wildcard and no regex: a page served from any other port on the same machine fails the
  preflight and is refused. This means Flutter Web must be launched with a pinned port,
  `flutter run -d chrome --web-port 8080`. The API is unauthenticated on free hosting, so a
  looser policy would let any page on the internet drive traffic through it from a visitor's
  browser. The Android and iOS builds are native HTTP clients and send no `Origin` header, so
  CORS does not apply to them and the graded mobile app is unaffected.
* **Methods:** `GET`, `POST`, `OPTIONS` only. `PUT`, `PATCH` and `DELETE` are refused because
  nothing in the API can be updated or deleted.
* **Headers:** `Content-Type` and `Accept` only, the minimum needed to post and receive JSON.
* **Credentials:** disabled. The service is stateless with no cookies or sessions, so allowing
  credentials would only widen the attack surface.

## Model retraining

`POST /retrain` accepts a CSV upload of new student records.

1. The upload is validated: required columns present, at least 50 rows, no unknown category values.
2. `mode=append` (default) adds the rows to the existing training data; `mode=replace` trains on
   the upload alone.
3. The full selection pipeline from the notebook is rerun (SGD linear regression, OLS linear
   regression, decision tree, random forest) and the lowest test RMSE wins, so retraining can also
   change which model family is serving.
4. With `adopt_only_if_better=true` (default) the new model replaces the live one only if its test
   RMSE beats the current model. When adopted it is written to disk and hot-swapped in memory, so
   there is no redeploy and no downtime.
5. The response returns the full leaderboard plus the before and after RMSE, and `GET /model-info`
   shows the live model and the last retraining timestamp.

## Repository structure

```
linear_regression_model/
├── README.md
└── summative/
    ├── linear_regression/
    │   ├── multivariate.ipynb        # Task 1: EDA, feature engineering, 4 models, plots
    │   ├── predict.py                # prediction function using the saved model
    │   ├── best_model.pkl            # best model + scaler + encoders
    │   ├── model_comparison.csv
    │   └── jamb_exam_results.csv
    ├── API/                          # Task 2
    │   ├── prediction.py             # FastAPI app: /predict, /retrain, /model-info
    │   ├── train.py                  # shared training and model-selection pipeline
    │   ├── best_model.pkl
    │   ├── data/jamb_exam_results.csv
    │   ├── requirements.txt
    │   └── render.yaml
    ├── FlutterApp/                   # Task 3
    │   ├── lib/main.dart             # single prediction page, 13 inputs, button, result area
    │   ├── lib/api_service.dart      # the API call
    │   └── pubspec.yaml
    └── pyproject.toml
```

## Running the notebook

```bash
uv sync
uv run jupyter notebook summative/linear_regression/multivariate.ipynb
uv run python summative/linear_regression/predict.py
```

## Running the API locally

```bash
cd summative/API
uv run uvicorn prediction:app --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

## Deploying the API on Render

1. Push this repository to GitHub.
2. On Render create a **New Web Service** and connect the repository.
3. Settings: Root Directory `summative/API`, Runtime `Python 3`,
   Build Command `pip install -r requirements.txt`,
   Start Command `uvicorn prediction:app --host 0.0.0.0 --port $PORT`.
   (`render.yaml` in `summative/API` already encodes this if you use Blueprint deploys.)
4. Deploy, then open `https://<your-service>.onrender.com/docs`.
5. Put that host into `ApiService.baseUrl` in the Flutter app, and into `ALLOWED_ORIGINS` in
   `prediction.py` if you also serve a web front end.

Free Render instances sleep when idle, so the first request after a pause can take up to a minute.

## Running the mobile app

Requires Flutter 3.22 or newer.

```bash
cd summative/FlutterApp
flutter create .          # generates the android/ and ios/ platform folders
flutter pub get
flutter run               # with an emulator running or a device connected
# For Flutter Web the port must be pinned, only 8080 (and 3000) pass the API's CORS policy:
flutter run -d chrome --web-port 8080
```

Then:

1. Open `lib/api_service.dart` and set `baseUrl` to your deployed Render URL.
2. For a release Android build, add
   `<uses-permission android:name="android.permission.INTERNET"/>` to
   `android/app/src/main/AndroidManifest.xml`.
3. In the app, tap **Load sample** to fill the 13 fields, then **Predict**. Numeric fields accept
   only digits and are range-checked, and the categorical fields open a picker so an invalid
   category cannot be typed. Out-of-range values and empty fields produce an error message in the
   result area instead of a request.
