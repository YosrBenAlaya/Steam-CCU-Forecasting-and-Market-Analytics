# Steam Monthly CCU Forecasting and Market Analytics

A machine learning application for forecasting monthly average concurrent players (CCU) of Steam games and exploring similar games through metadata and player activity analysis.

## 1. Project Overview

This project develops a data-driven system for monthly Steam player activity forecasting.

The main forecasting workflow allows a user to provide a game's name and its six most recent consecutive monthly average-player observations. The system uses a trained machine learning model to predict the average concurrent players for the following calendar month.

The application also provides a similar-game comparison workflow. It uses Steam game metadata and historical player activity to identify comparable games and explore their performance.

## 2. Main Features

- **Overview:** Project information, dataset statistics, and forecasting model summary.
- **Data Analysis:** Dataset exploration, validation results, chronological splits, and model evaluation.
- **Monthly Forecasting:** Predict next-month average CCU from six or more consecutive monthly observations.
- **Similar Game Comparison:** Explore similar Steam games using game metadata and historical player activity.
- **Reports:** Generate and export forecasting and comparison reports.

## 3. System Architecture

The application consists of two main components.

### Frontend

- React
- TypeScript
- Vite
- Tailwind CSS

The frontend provides the user interface and communicates with the backend through HTTP API requests.

### Backend

- Python
- FastAPI
- Pandas and NumPy
- Scikit-learn
- Joblib
- SQLite

The backend handles data access, forecasting requests, model inference, game comparisons, and analysis endpoints.

### Machine Learning Pipeline

The forecasting pipeline includes:

1. Data loading and preparation.
2. Monthly target construction.
3. Feature engineering using historical observations.
4. Chronological training, validation, and test splitting.
5. Model selection and evaluation.
6. Production model training and serialization.
7. API-based prediction.

## 4. Datasets

The project uses three main data sources or dataset components.

| Dataset | Description | Role |
|---|---|---|
| `games.csv` | Steam game catalog containing game identifiers, names, release dates, prices, genres, categories, and tags. | Game metadata and comparison |
| `steam_monthly_players.csv` | Historical monthly player statistics, including average players, peak players, and player changes. | Forecasting and player activity analysis |
| `monthly_forecasting_training_v1.csv` | Prepared monthly forecasting examples with engineered features and next-month targets. | Model development and evaluation |

### Dataset locations

```text
data/
├── raw/
│   ├── games.csv
│   └── steam_monthly_players.csv
└── processed/
    ├── monthly_forecasting_training_v1.csv
    ├── monthly_forecasting_validation_summary.csv
    └── recommendation_catalog.sqlite
```

The raw datasets and prepared training dataset are large files. They are excluded from ordinary Git commits. Their availability is required to reproduce the complete data preparation and training workflow.

The SQLite recommendation catalog is generated locally from the two raw CSV datasets. It is also excluded from Git commits.

## 5. Forecasting Methodology

### Prediction workflow

The client provides:

- A game name, used as a display label.
- At least six consecutive monthly average-player observations.

The backend validates the observations and constructs the model features.

The model predicts the next calendar month's average concurrent players.

Missing months are not artificially filled with invented observations.

### Feature Engineering

The production model uses nine historical features:

- Current input average players.
- Previous month's average players.
- One-month absolute change.
- One-month percentage change.
- Two-month rolling average.
- Three-month rolling average.
- Three-month trend.
- Monthly sine seasonality.
- Monthly cosine seasonality.

These features are derived from the supplied historical observations and calendar information.

### Production Model

The selected production algorithm is **Extra Trees Regressor**.

The target variable uses a `log1p` transformation during model training.

The final production model is stored at:

```text
models/monthly_forecasting_production/final_model.joblib
```

The production model was fitted using 496,360 training and validation examples.

## 6. Model Evaluation

The dataset was divided chronologically to preserve the time order of observations.

The held-out test set contains 42,375 examples, covering target months from October 2024 to September 2025.

### Production Test Results

| Metric | Result |
|---|---:|
| MAE | 106.1619 |
| RMSE | 1201.5589 |
| R² | 0.995247 |
| Median Absolute Error | 2.08914 |
| Mean Absolute Percentage Error | 17.3319% |
| Median Absolute Percentage Error | 10.8604% |
| Predictions within 10% | 47.0041% |
| Predictions within 20% | 72.4106% |

These results describe the held-out evaluation of the selected production model.

Experimental model comparisons and metadata experiments are separate from these production test results.

## 7. Installation

### Requirements

- Python 3.13.1
- Node.js and npm
- Git (optional)

### Backend installation

From the project root:

```bash
python -m venv .venv
```

Activate the environment.

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

Install the backend dependencies:

```bash
pip install -r requirements.txt
```

Ensure the two raw datasets are available in `data/raw/` and the production model is present in its documented location.

### Build the recommendation catalog

The similar-game comparison system uses a SQLite database generated from the raw game metadata and monthly player datasets.

After placing `games.csv` and `steam_monthly_players.csv` in `data/raw/`, run this command from the project root:

```bash
python -m src.steam_ccu.recommendation_catalog_store
```

The command builds and verifies:

```text
data/processed/recommendation_catalog.sqlite
```

This database is a generated runtime artifact. It does not need to be committed to GitHub.

### Frontend installation

Open a second terminal:

```bash
cd frontend
npm ci
```

## 8. Running the Application

### Start the backend

From the project root, with the Python environment activated:

```bash
python -m uvicorn src.steam_ccu.api:app --reload
```

The backend runs at:

```text
http://localhost:8000
```

FastAPI documentation is available at:

```text
http://localhost:8000/docs
```

### Start the frontend

From the `frontend/` directory:

```bash
npm run dev
```

Open the local Vite URL displayed in the terminal, normally:

```text
http://localhost:5173
```

Both the backend and frontend must be running for the complete application to work.

## 9. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Backend health check |
| POST | `/api/predict` | Forecast next-month average CCU |
| GET | `/api/games/metadata-options` | Retrieve available metadata options |
| POST | `/api/recommendations/profile` | Generate similar-game profile recommendations |
| GET | `/api/games/search` | Search the Steam game catalog |
| GET | `/api/games/{app_id}/recommendations` | Retrieve game recommendations |
| GET | `/api/overview` | Retrieve project overview information |
| GET | `/api/analysis` | Retrieve data analysis and evaluation information |

### Example prediction request

```json
{
  "game_name": "Example Game",
  "observations": [
    {"month": "2026-07", "avg_players": 100},
    {"month": "2026-08", "avg_players": 110},
    {"month": "2026-09", "avg_players": 120},
    {"month": "2026-10", "avg_players": 130},
    {"month": "2026-11", "avg_players": 140},
    {"month": "2026-12", "avg_players": 150}
  ]
}
```

The response includes the input month, prediction month, predicted average CCU, and number of consecutive historical observations.

## 10. Testing

### Backend tests

From the project root:

```bash
python -m unittest discover -s tests
```

### Frontend tests

From the `frontend/` directory:

```bash
npm test
```

### Frontend linting

```bash
npm run lint
```

### Frontend production build

```bash
npm run build
```

### Verified test results

- Backend: 238 tests passed.
- Frontend: 56 tests passed.
- Frontend lint: 0 warnings and 0 errors.
- Frontend TypeScript compilation and production build: successful.
- Backend health, overview, and analysis endpoints: successful.
- Production prediction API: successfully tested using the copied production model.

## 11. Project Structure

```text
Steam_Monthly_CCU_Forecasting_Submission/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── tests/
│   └── package.json
│
├── models/
│   └── monthly_forecasting_production/
│       └── final_model.joblib
│
├── reports/
│   ├── monthly_forecasting_eda/
│   ├── monthly_forecasting_training_v1/
│   ├── monthly_forecasting_production/
│   ├── monthly_forecasting_feature_experiments/
│   └── monthly_forecasting_metadata_experiments/
│
├── src/
│   └── steam_ccu/
│
├── tests/
│
├── requirements.txt
└── README.md
```

## 12. Limitations and Reproducibility

- Forecast quality depends on the quality and continuity of the historical monthly observations.
- The model predicts average concurrent players, not peak players or total monthly active users.
- The model's evaluation results reflect the historical held-out test period and do not guarantee future prediction accuracy.
- The game name is used as a display label in the forecasting workflow; the forecast is based on the supplied observations.
- Large raw and processed datasets are not included in ordinary Git commits.
- The SQLite recommendation catalog must be generated locally from the required raw datasets before using the similar-game comparison functionality.
- Reproducing the complete data preparation and model training pipeline requires access to the original datasets.
- Experimental model results must be distinguished from the selected production model's held-out test results.