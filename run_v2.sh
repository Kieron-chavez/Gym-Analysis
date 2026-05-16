#!/bin/bash
# =============================================================================
# run_v2.sh  —  V2: Real API geo data + synthetic gym data
#
# Data: Synthetic gym locations + REAL Census demographics + REAL Google
#       Places competitors/POIs + REAL Google drive times
#
# Run pull steps once — they skip themselves if output already exists.
# After pulling, commit gym-site-ml/data/raw/ to git so teammates
# never need API keys.
#
# Usage: bash run_v2.sh
#
# Prerequisites (first run only):
#   API keys are already set in the pull scripts.
#   Google APIs enabled: Distance Matrix, Places, Geocoding
# =============================================================================

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   GYM SITE ML  —  V2: REAL GEO DATA PIPELINE    ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

echo "▶ Step 1: Generate synthetic gym locations (base for API lookups)"
"$PYTHON" gym-site-ml/scripts/01_generate_synthetic_data.py
echo ""

echo "▶ Step 2a: Pull Census ACS demographics (FREE — skips if done)"
"$PYTHON" gym-site-ml/scripts/pull_census_data.py
echo ""

echo "▶ Step 2b: Pull Census tract centroids (FREE — skips if done)"
"$PYTHON" gym-site-ml/scripts/pull_tract_centroids.py
echo ""

echo "▶ Step 2c: Pull Google Places — competitors + POIs (~\$12, skips if done)"
"$PYTHON" gym-site-ml/scripts/pull_google_places.py
echo ""

echo "▶ Step 2d: Pull Google Distance Matrix — drive times (~\$45, skips if done)"
"$PYTHON" gym-site-ml/scripts/pull_drive_times.py
echo ""

echo "▶ Step 3: Feature engineering with real geo data + synthetic check-ins"
"$PYTHON" gym-site-ml/scripts/02b_feature_engineering_real.py
echo ""

echo "▶ Step 4: Train model + back-test"
"$PYTHON" gym-site-ml/scripts/03_train_model.py \
  --version v2 \
  --features-file model_features_real.csv \
  --manifest-file feature_manifest_real.json
echo ""

echo "▶ Step 5: Score example candidate location"
"$PYTHON" gym-site-ml/scripts/04_score_new_location.py \
  --version v2 \
  --features-file model_features_real.csv \
  --manifest-file feature_manifest_real.json
echo ""

echo "╔══════════════════════════════════════════════════╗"
echo "║  V2 COMPLETE                                     ║"
echo "║  Charts  → gym-site-ml/outputs/v2/charts/       ║"
echo "║  Reports → gym-site-ml/outputs/v2/reports/      ║"
echo "║  Model   → gym-site-ml/models/v2/xgb_model.json ║"
echo "║                                                  ║"
echo "║  Raw API data saved → gym-site-ml/data/raw/     ║"
echo "║  Commit it so teammates skip the API pulls.      ║"
echo "╚══════════════════════════════════════════════════╝"
