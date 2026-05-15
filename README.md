# Gym-Analysis
ML Pipeline
# Gym Site Selection ML

Predicts gym location performance for large fitness chains using their own historical data + public geographic features.

## Quick Start (collaborator onboarding)

```bash
# 1. Clone the repo
git clone https://github.com/Kieron-chavez/Gym-Analysis.git
cd gym-site-ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline (generates data, trains model, outputs charts)
bash run_pipeline.sh
```

That's it. No data seeding needed — Step 1 generates everything.

---

## Project Structure

```
gym-site-ml/
├── config/
│   └── config.py          ← ALL constants live here (change chain, tweak weights, etc.)
├── data/
│   ├── raw/               ← Real API pulls go here (Census, Google, etc.)
│   ├── synthetic/         ← Generated fake data (committed to repo for collab)
│   └── processed/         ← model_features.csv + feature_manifest.json
├── scripts/
│   ├── 01_generate_synthetic_data.py  ← Creates gym_master + checkin_history
│   ├── 02_feature_engineering.py      ← Builds model-ready feature matrix
│   ├── 03_train_model.py              ← XGBoost + LOO CV + charts
│   └── 04_score_new_location.py       ← Score any candidate address
├── models/
│   └── xgb_model.json     ← Trained model (committed after first run)
├── outputs/
│   ├── charts/            ← backtest.png, feature_importance.png, score_ranking.png
│   └── reports/           ← model_report.json, example_site_score.json
└── run_pipeline.sh        ← Run everything in order
```

---

## Scripts in Order

| Script | What it does | Input | Output |
|--------|-------------|-------|--------|
| `01_generate_synthetic_data.py` | Creates realistic fake EOS data | config.py | `data/synthetic/` |
| `02_feature_engineering.py` | Computes model features + target variable | `data/synthetic/` | `data/processed/model_features.csv` |
| `03_train_model.py` | Trains XGBoost, runs LOO CV, generates charts | `data/processed/` | `models/`, `outputs/` |
| `04_score_new_location.py` | Scores a new candidate location | trained model | site score + revenue projection |

---

## Swapping in Real EOS Data

When EOS provides their actual exports:

1. Place `gym_master.csv` and `checkin_history.csv` in `data/raw/`
2. In `02_feature_engineering.py`, change the two load lines:
   ```python
   # FROM:
   gym_master = pd.read_csv(DATA_SYNTHETIC / "gym_master.csv")
   checkins   = pd.read_csv(DATA_SYNTHETIC / "checkin_history.csv")
   
   # TO:
   gym_master = pd.read_csv(DATA_RAW / "gym_master.csv")
   checkins   = pd.read_csv(DATA_RAW / "checkin_history.csv")
   ```
3. Run `bash run_pipeline.sh`

Everything else is identical. The model trains on their real data automatically.

---

## V1 Success Definition

- MAPE ≤ 20% on LOO cross-validation
- Feature importance: income + age_18_34 rank in top 3
- Back-test scatter shows clear positive correlation (R² > 0.5)
- `04_score_new_location.py` returns a score + revenue range for any input

---

## Config Reference

Key values to change in `config/config.py`:

```python
CHAIN_NAME       = "EOS_SYNTHETIC"   # Change per customer
N_LOCATIONS      = 42                # Update when real data arrives
RAMP_UP_MONTHS   = 6                 # Adjust if EOS ramps faster/slower
V1_SUCCESS_MAE_PCT = 0.20            # 20% threshold for V1 pass

SIGNAL_WEIGHTS = {                   # Known signal baked into synthetic data
    "income_score":            0.30,
    "age_18_34_score":         0.25,
    "competition_penalty":     0.20,
    "cannibalization_penalty": 0.15,
    "retail_density_score":    0.10,
}
```

---

## Requirements

```
xgboost>=1.7
lightgbm>=3.3
scikit-learn>=1.2
pandas>=1.5
numpy>=1.23
matplotlib>=3.6
plotly>=5.10
scipy>=1.9
```