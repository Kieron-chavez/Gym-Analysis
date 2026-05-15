#!/bin/bash
# =============================================================================
# pull_all_data.sh
#
# Runs all public data pulls in the correct order.
# Each script skips itself if output already exists — safe to re-run.
#
# RUN THIS ONCE. Then commit data/raw/ to GitHub.
# Your partner clones the repo and never needs API keys.
#
# Usage:
#   bash pull_all_data.sh
#
# Prerequisites:
#   1. Paste CENSUS_API_KEY into scripts/pull_census_data.py
#   2. Paste GOOGLE_API_KEY into:
#        scripts/pull_google_places.py
#        scripts/pull_drive_times.py
#   3. Enable these Google APIs in Cloud Console:
#        - Geocoding API
#        - Distance Matrix API
#        - Places API
#
# Estimated total cost: ~$55 (covered by Google's free $200/mo credit)
# Estimated total time: ~20 minutes
# =============================================================================

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║         PUBLIC DATA PULL — ONE TIME ONLY         ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

echo "▶ Step 1: Census ACS demographics (FREE)"
python scripts/pull_census_data.py
echo ""

echo "▶ Step 2: Census tract centroids (FREE)"
python scripts/pull_tract_centroids.py
echo ""

echo "▶ Step 3: Google Places — competitors + POIs (~\$12)"
python scripts/pull_google_places.py
echo ""

echo "▶ Step 4: Google Distance Matrix — drive times (~\$45)"
python scripts/pull_drive_times.py
echo ""

echo "▶ Step 5: Build real feature matrix"
python scripts/02b_feature_engineering_real.py
echo ""

echo "╔══════════════════════════════════════════════════╗"
echo "║  ALL DATA PULLED                                 ║"
echo "║                                                  ║"
echo "║  Now commit data/raw/ to GitHub:                 ║"
echo "║    git add data/raw/                             ║"
echo "║    git add data/processed/                       ║"
echo "║    git commit -m 'feat: add real API data'       ║"
echo "║    git push                                      ║"
echo "║                                                  ║"
echo "║  Your partner clones and goes — no keys needed.  ║"
echo "╚══════════════════════════════════════════════════╝"