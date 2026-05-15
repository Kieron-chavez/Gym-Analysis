# Gym Site Selection ML

Predicts gym location performance for large fitness chains using their own historical data + public geographic features.

## Quick Start

**You (first time — has API keys):**
```bash
git clone <your-repo-url> && cd gym-site-ml
pip install -r requirements.txt

# Paste Census + Google keys into the pull scripts (see API Keys section below)
bash pull_all_data.sh        # ~20 min, ~$55 total, runs ONCE

git add data/raw/ data/processed/
git commit -m "feat: add real API data"
git push
```

**Collaborator (after data is committed to repo):**
```bash
git clone <your-repo-url> && cd gym-site-ml
pip install -r requirements.txt
bash run_pipeline.sh         # trains model, outputs charts — no API keys needed
```

All pulled API data is committed to `data/raw/`. Nobody else needs API keys.

---

## API Keys (first-time setup only)

You need two keys. Both have free tiers that cover this project.

**Census API key** — completely free, no billing:
- Sign up: https://api.census.gov/data/key_signup.html
- Paste into: `scripts/pull_census_data.py` → `CENSUS_API_KEY = "..."`

**Google Maps API key** — $200/month free credit (this project costs ~$55):
- Sign up: https://console.cloud.google.com/google/maps-apis
- Enable: Distance Matrix API, Places API, Geocoding API
- Paste into: `scripts/pull_google_places.py` → `GOOGLE_API_KEY = "..."`
- Paste into: `scripts/pull_drive_times.py` → `GOOGLE_API_KEY = "..."`

**Important:** Never commit your actual keys. The scripts have `"YOUR_KEY_HERE"` placeholders — paste locally, don't push.

---

## Project Structure

```
gym-site-ml/
├── config/
│   └── config.py                    ← ALL constants (chain name, weights, etc.)
├── data/
│   ├── raw/                         ← Committed to GitHub after first pull
│   │   ├── census_tracts_combined.csv
│   │   ├── tract_centroids_az.csv
│   │   ├── gym_to_gym_drive_times.csv
│   │   ├── gym_to_tract_drive_times.csv
│   │   ├── competitors_per_gym.csv
│   │   └── pois_per_gym.csv
│   ├── synthetic/                   ← Committed (generated fake EOS data)
│   │   ├── gym_master.csv
│   │   └── checkin_history.csv
│   └── processed/                   ← Committed (model-ready feature matrices)
│       ├── model_features.csv       ← synthetic geo features
│       ├── model_features_real.csv  ← real API geo features
│       └── feature_manifest*.json
├── scripts/
│   ├── pull_census_data.py          ← One-time: Census ACS demographics
│   ├── pull_tract_centroids.py      ← One-time: tract lat/lon centroids
│   ├── pull_google_places.py        ← One-time: competitors + POIs
│   ├── pull_drive_times.py          ← One-time: gym-to-gym + gym-to-tract
│   ├── 01_generate_synthetic_data.py
│   ├── 02_feature_engineering.py    ← uses synthetic geo features
│   ├── 02b_feature_engineering_real.py  ← uses real API geo features
│   ├── 03_train_model.py
│   └── 04_score_new_location.py
├── models/
│   └── xgb_model.json
├── outputs/
│   ├── charts/                      ← backtest.png, feature_importance.png
│   └── reports/
├── pull_all_data.sh                 ← Run once to pull all public API data
├── run_pipeline.sh                  ← Run to train model + generate charts
└── .gitignore
```

---

## Data Sources

| File | Source | Cost | One-time? |
|------|--------|------|-----------|
| census_tracts_combined.csv | Census ACS API | Free | Yes |
| tract_centroids_az.csv | Census Gazetteer | Free | Yes |
| competitors_per_gym.csv | Google Places API | ~$4 | Yes |
| pois_per_gym.csv | Google Places API | ~$8 | Yes |
| gym_to_gym_drive_times.csv | Google Distance Matrix | ~$9 | Yes |
| gym_to_tract_drive_times.csv | Google Distance Matrix | ~$40 | Yes |

---

## Swapping in Real EOS Data

When EOS provides their actual exports:

1. Place `gym_master.csv` and `checkin_history.csv` in `data/raw/eos_private/` (gitignored)
2. In `02b_feature_engineering_real.py`, update the two load lines:
   ```python
   gym_master = pd.read_csv(DATA_RAW / "eos_private" / "gym_master.csv")
   checkins   = pd.read_csv(DATA_RAW / "eos_private" / "checkin_history.csv")
   ```
3. Run `python scripts/02b_feature_engineering_real.py` then `python scripts/03_train_model.py`

All geographic features (Census, Google) remain identical — only the performance history changes.

---

## V1 Success Definition

- MAPE ≤ 20% on LOO cross-validation
- Feature importance: income + age_18_34 rank in top 3
- Back-test scatter shows clear positive correlation (R² > 0.5)
- `04_score_new_location.py` returns score + revenue range for any address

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