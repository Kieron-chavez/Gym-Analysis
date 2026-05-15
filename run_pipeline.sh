#!/bin/bash
# =============================================================================
# run_pipeline.sh
# Run the full ML pipeline from scratch.
# Usage: bash run_pipeline.sh
# =============================================================================

set -e  # Exit on any error

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║     GYM SITE SELECTION ML — FULL PIPELINE        ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

echo "▶ Step 1: Generate synthetic data"
python gym-site-ml/scripts/01_generate_synthetic_data.py
echo ""

echo "▶ Step 2: Feature engineering"
python gym-site-ml/scripts/02_feature_engineering.py
echo ""

echo "▶ Step 3: Train model + back-test"
python gym-site-ml/scripts/03_train_model.py
echo ""

echo "▶ Step 4: Score example candidate location"
python gym-site-ml/scripts/04_score_new_location.py
echo ""

echo "╔══════════════════════════════════════════════════╗"
echo "║  PIPELINE COMPLETE                               ║"
echo "║  Charts  → outputs/charts/                      ║"
echo "║  Reports → outputs/reports/                     ║"
echo "║  Model   → models/xgb_model.json                ║"
echo "╚══════════════════════════════════════════════════╝"