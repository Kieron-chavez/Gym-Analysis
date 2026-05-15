# =============================================================================
# scripts/02_feature_engineering.py
#
# Reads gym_master.csv + checkin_history.csv
# Computes the model target variable (avg_daily_checkins_12mo)
# Outputs: data/processed/model_features.csv
#
# SWAP POINT: When real EOS data arrives, only this script changes.
# The model training script (03_) reads model_features.csv and never
# needs to know whether the underlying data is synthetic or real.
# =============================================================================

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from config.config import *


def load_data():
    """Load synthetic (or real) exports."""
    gym_master = pd.read_csv(DATA_SYNTHETIC / "gym_master.csv", parse_dates=["grand_opening_date"])
    checkins   = pd.read_csv(DATA_SYNTHETIC / "checkin_history.csv", parse_dates=["date"])
    print(f"Loaded {len(gym_master)} gyms, {len(checkins):,} check-in rows")
    return gym_master, checkins


def compute_target_variable(gym_master, checkins):
    """
    Target: avg daily check-ins during months 10-14 after opening.
    Using months 10-14 (not exactly 12) captures mature performance
    while smoothing out the exact anniversary month noise.
    """
    targets = []

    for _, gym in gym_master.iterrows():
        gid       = gym["gym_id"]
        open_date = gym["grand_opening_date"]

        # Window: days 300–420 after opening (months 10–14)
        window_start = open_date + pd.Timedelta(days=300)
        window_end   = open_date + pd.Timedelta(days=420)

        mask = (
            (checkins["gym_id"] == gid) &
            (checkins["date"] >= window_start) &
            (checkins["date"] <= window_end) &
            (checkins["gym_was_open"] == True)
        )
        window_data = checkins[mask]

        if len(window_data) < 14:
            # Not enough data in window — use whatever we have
            avg = checkins[
                (checkins["gym_id"] == gid) &
                (checkins["gym_was_open"] == True)
            ]["checkin_count"].mean()
        else:
            avg = window_data["checkin_count"].mean()

        targets.append({
            "gym_id": gid,
            MODEL_TARGET: round(avg, 2),
            "window_days_available": len(window_data),
        })

    return pd.DataFrame(targets)


def compute_monthly_growth(gym_master, checkins):
    """
    Additional feature: month-over-month check-in growth rate in first 6 months.
    Captures how well the gym launched — strong opens often stay strong.
    """
    growth_rows = []

    for _, gym in gym_master.iterrows():
        gid       = gym["gym_id"]
        open_date = gym["grand_opening_date"]

        month1_mask = (
            (checkins["gym_id"] == gid) &
            (checkins["date"] >= open_date) &
            (checkins["date"] < open_date + pd.Timedelta(days=30)) &
            (checkins["gym_was_open"] == True)
        )
        month6_mask = (
            (checkins["gym_id"] == gid) &
            (checkins["date"] >= open_date + pd.Timedelta(days=150)) &
            (checkins["date"] < open_date + pd.Timedelta(days=180)) &
            (checkins["gym_was_open"] == True)
        )

        m1 = checkins[month1_mask]["checkin_count"].mean()
        m6 = checkins[month6_mask]["checkin_count"].mean()

        if pd.isna(m1) or m1 == 0 or pd.isna(m6):
            growth = 0.0
        else:
            growth = (m6 - m1) / m1

        growth_rows.append({
            "gym_id": gid,
            "launch_growth_m1_to_m6": round(growth, 4),
            "avg_checkins_month1": round(m1, 2) if not pd.isna(m1) else 0,
        })

    return pd.DataFrame(growth_rows)


def build_feature_matrix(gym_master, targets, growth):
    """
    Join everything into one clean model-ready dataframe.
    Columns prefixed with _ are ground-truth labels (not model inputs).
    """
    # Static features from gym master
    static_features = [
        "gym_id", "gym_name", "cluster", "latitude", "longitude",
        "grand_opening_date", "square_footage", "tier", "monthly_dues_base",
        # Geographic (Census + Places)
        "median_household_income", "pct_age_18_34", "retail_density_score",
        "pct_renters", "population_density", "school_count_2mi",
        "distance_to_freeway_mi", "apartment_density_score",
        # Competition
        "competitor_count_3mi", "competitor_count_5mi",
        "competitor_density_score", "nearest_competitor_min",
        "nearest_brand_location_mi", "cannibalization_overlap_pct",
        # Ground truth labels (underscore = not used as model input)
        "_true_performance_score", "_mature_daily_checkins",
    ]

    df = gym_master[static_features].copy()

    # Merge target
    df = df.merge(targets, on="gym_id", how="left")

    # Merge launch growth features
    df = df.merge(growth, on="gym_id", how="left")

    # Derived features
    df["income_per_sqft_market"] = (
        df["median_household_income"] / df["square_footage"]
    ).round(4)

    df["target_demo_density"] = (
        df["pct_age_18_34"] * df["population_density"]
    ).round(2)

    df["competition_pressure"] = (
        df["competitor_density_score"] * (1 - df["cannibalization_overlap_pct"] * 0.5)
    ).round(4)

    df["tier_is_black_card"] = (df["tier"] == "Black Card").astype(int)

    # Months since opening (as of today — used for maturity context)
    df["months_since_opening"] = (
        (pd.Timestamp.today() - df["grand_opening_date"]).dt.days / 30.44
    ).round(1)

    return df


def validate_features(df):
    """Basic sanity checks before saving."""
    issues = []

    null_counts = df.isnull().sum()
    nulls = null_counts[null_counts > 0]
    if len(nulls) > 0:
        issues.append(f"Null values found:\n{nulls}")

    if df[MODEL_TARGET].min() < 0:
        issues.append("Negative target values found")

    if df[MODEL_TARGET].isnull().any():
        issues.append("Null target values found")

    if issues:
        print("\n⚠ VALIDATION ISSUES:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✓ All validation checks passed")

    # Summary stats
    print(f"\nTarget variable ({MODEL_TARGET}) summary:")
    print(df[MODEL_TARGET].describe().round(1).to_string())

    return len(issues) == 0


def main():
    print("=" * 60)
    print("Feature Engineering Pipeline")
    print("=" * 60)

    print("\n[1/5] Loading data...")
    gym_master, checkins = load_data()

    print("\n[2/5] Computing target variable (avg check-ins at 12mo maturity)...")
    targets = compute_target_variable(gym_master, checkins)
    print(f"      Target range: {targets[MODEL_TARGET].min():.0f} – {targets[MODEL_TARGET].max():.0f}")

    print("\n[3/5] Computing launch growth features...")
    growth = compute_monthly_growth(gym_master, checkins)

    print("\n[4/5] Building feature matrix...")
    features_df = build_feature_matrix(gym_master, targets, growth)
    print(f"      Shape: {features_df.shape[0]} rows × {features_df.shape[1]} columns")

    print("\n[5/5] Validating features...")
    valid = validate_features(features_df)

    if valid:
        out_path = DATA_PROCESSED / "model_features.csv"
        features_df.to_csv(out_path, index=False)
        print(f"\n✓ Saved → {out_path}")

        # Save column manifest for collaborator reference
        manifest = {
            "model_input_features": [
                c for c in features_df.columns
                if not c.startswith("_")
                and c not in ["gym_id", "gym_name", "cluster",
                              "grand_opening_date", MODEL_TARGET]
            ],
            "target": MODEL_TARGET,
            "id_cols": ["gym_id", "gym_name"],
            "label_cols": ["_true_performance_score", "_mature_daily_checkins"],
            "n_samples": len(features_df),
        }

        import json
        manifest_path = DATA_PROCESSED / "feature_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"✓ Feature manifest saved → {manifest_path}")
        print(f"\n  Model input features ({len(manifest['model_input_features'])}):")
        for feat in manifest["model_input_features"]:
            print(f"    - {feat}")
    else:
        print("\n✗ Fix validation issues before proceeding")


if __name__ == "__main__":
    main()