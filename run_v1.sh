#!/bin/bash
# =============================================================================
# run_v1.sh  —  V1: Fully synthetic pipeline
#
# Data: Synthetic gym locations + synthetic geo/demographic features
# Use:  Baseline model, sanity-checking, pipeline development
#
# Usage: bash run_v1.sh
# =============================================================================

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   GYM SITE ML  —  V1: SYNTHETIC PIPELINE        ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

echo "▶ Step 1: Generate synthetic gym data"
"$PYTHON" gym-site-ml/scripts/01_generate_synthetic_data.py
echo ""

echo "▶ Step 2: Feature engineering (synthetic geo features)"
"$PYTHON" gym-site-ml/scripts/02_feature_engineering.py
echo ""

echo "▶ Step 3: Train model + back-test"
"$PYTHON" gym-site-ml/scripts/03_train_model.py \
  --version v1 \
  --features-file model_features.csv \
  --manifest-file feature_manifest.json
echo ""

echo "▶ Step 4: Score example candidate location"
"$PYTHON" gym-site-ml/scripts/04_score_new_location.py \
  --version v1 \
  --features-file model_features.csv \
  --manifest-file feature_manifest.json
echo ""

echo "╔══════════════════════════════════════════════════╗"
echo "║  V1 COMPLETE                                     ║"
echo "║  Charts  → gym-site-ml/outputs/v1/charts/       ║"
echo "║  Reports → gym-site-ml/outputs/v1/reports/      ║"
echo "║  Model   → gym-site-ml/models/v1/xgb_model.json ║"
echo "╚══════════════════════════════════════════════════╝"
