# =============================================================================
# scripts/01_generate_synthetic_data.py
#
# Generates two files that mirror real EOS exports:
#   data/synthetic/gym_master.csv
#   data/synthetic/checkin_history.csv
#
# The known performance signal is baked into each gym's geographic features.
# The ML model's job is to rediscover that signal.
# =============================================================================

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from datetime import date, timedelta
import json

# from config.config import *


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_miles(lat1, lon1, lat2, lon2):
    """Straight-line distance in miles between two lat/lon points."""
    R = 3_958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def generate_coordinates():
    """Place gyms in realistic Arizona metro clusters."""
    rng = np.random.default_rng(RANDOM_SEED)
    coords = []
    for name, clat, clon, radius, n in AZ_CLUSTERS:
        for _ in range(n):
            angle = rng.uniform(0, 2 * np.pi)
            dist  = rng.uniform(0, radius)
            lat   = clat + dist * np.sin(angle)
            lon   = clon + dist * np.cos(angle)
            coords.append((name, round(lat, 6), round(lon, 6)))
    return coords


def generate_addresses(coords, rng):
    """Generate plausible Arizona street addresses."""
    street_types = ["Rd", "Blvd", "Ave", "Dr", "Way", "Pkwy", "St"]
    street_names = [
        "Power", "Dobson", "Alma School", "Gilbert", "Chandler",
        "Val Vista", "Ellsworth", "Signal Butte", "Greenfield",
        "McQueen", "Cooper", "Lindsay", "Higley", "Recker",
        "Stapley", "Country Club", "Mesa", "Main", "Center",
        "Southern", "Baseline", "Guadalupe", "Ray", "Pecos",
        "Warner", "Germann", "Queen Creek", "Williams Field",
        "Ocotillo", "Riggs", "Hunt", "Sossaman", "Hawes",
        "Bush", "Crismon", "Combs", "Meridian", "Ironwood",
        "Goldfield", "Schnepf", "Rittenhouse", "San Tan",
    ]
    cities = {
        "Phoenix": "Phoenix", "Mesa": "Mesa", "Chandler": "Chandler",
        "Scottsdale": "Scottsdale", "Tempe": "Tempe",
        "Gilbert": "Gilbert", "Peoria": "Peoria",
    }
    addresses = []
    for cluster_name, lat, lon in coords:
        number = rng.integers(100, 9999)
        street = rng.choice(street_names)
        stype  = rng.choice(street_types)
        city   = cities.get(cluster_name, "Mesa")
        zip_   = rng.integers(85200, 85399)
        addresses.append(f"{number} {street} {stype}, {city}, AZ {zip_}")
    return addresses


# ---------------------------------------------------------------------------
# Geographic feature simulation
# (These proxy real Census + Places API values — swapped for real pulls later)
# ---------------------------------------------------------------------------

def generate_geographic_features(coords, rng):
    """
    Simulate the features we'll pull from Census + Google APIs.
    Each feature is tied to the cluster to make it spatially realistic.
    Scottsdale → higher income. Tempe/Mesa → younger population. Etc.
    """
    cluster_profiles = {
        #            income_base  age1834_base  retail_base  renter_base
        "Phoenix":    (55_000,     0.28,         0.65,        0.45),
        "Mesa":       (58_000,     0.26,         0.60,        0.38),
        "Chandler":   (78_000,     0.24,         0.70,        0.30),
        "Scottsdale": (92_000,     0.22,         0.80,        0.28),
        "Tempe":      (52_000,     0.38,         0.75,        0.55),
        "Gilbert":    (82_000,     0.25,         0.68,        0.22),
        "Peoria":     (68_000,     0.23,         0.55,        0.32),
    }

    features = []
    for cluster_name, lat, lon in coords:
        inc_base, age_base, ret_base, rent_base = cluster_profiles[cluster_name]

        income       = max(30_000, rng.normal(inc_base, inc_base * 0.12))
        pct_age_1834 = np.clip(rng.normal(age_base, 0.04), 0.10, 0.55)
        retail_score = np.clip(rng.normal(ret_base, 0.10), 0.1, 1.0)
        pct_renters  = np.clip(rng.normal(rent_base, 0.06), 0.05, 0.80)
        pop_density  = rng.uniform(2_000, 12_000)   # people per sq mile
        school_count = rng.integers(0, 8)
        freeway_dist = rng.uniform(0.2, 4.5)        # miles

        features.append({
            "median_household_income":  round(income, 0),
            "pct_age_18_34":            round(pct_age_1834, 4),
            "retail_density_score":     round(retail_score, 4),
            "pct_renters":              round(pct_renters, 4),
            "population_density":       round(pop_density, 0),
            "school_count_2mi":         int(school_count),
            "distance_to_freeway_mi":   round(freeway_dist, 3),
            "apartment_density_score":  round(pct_renters * (pop_density / 12_000), 4),
        })
    return features


def generate_competition_features(coords, rng):
    """Simulate competitor counts and cannibalization."""
    n = len(coords)
    comp_features = []

    for i, (cluster_i, lat_i, lon_i) in enumerate(coords):
        # Competitors: denser metros have more
        cluster_density = {
            "Phoenix": 8, "Mesa": 7, "Chandler": 5,
            "Scottsdale": 6, "Tempe": 9, "Gilbert": 4, "Peoria": 3,
        }
        base = cluster_density.get(cluster_i, 5)
        comp_3mi = int(np.clip(rng.normal(base, 1.5), 0, 18))
        comp_5mi = int(np.clip(rng.normal(base * 1.8, 2), comp_3mi, 28))

        # Weighted competitor score (big-box hurts more than boutique)
        # Assume ~60% big-box, 40% boutique in mix
        comp_density_score = round((comp_3mi * 0.6 + comp_3mi * 0.4 * 0.3) / 10, 4)

        # Nearest competitor drive time (minutes)
        nearest_comp_min = round(rng.uniform(2, 18), 1)

        # Cannibalization: find nearest same-brand location
        same_brand_dists = []
        for j, (cluster_j, lat_j, lon_j) in enumerate(coords):
            if i != j:
                d = haversine_miles(lat_i, lon_i, lat_j, lon_j)
                same_brand_dists.append(d)
        nearest_brand_mi = min(same_brand_dists)

        # Overlap % — closer = more cannibalization
        # Rough model: full overlap <2mi, zero overlap >8mi
        overlap = np.clip(1 - (nearest_brand_mi - 2) / 6, 0, 1)
        cannibalization_pct = round(float(overlap) * rng.uniform(0.7, 1.0), 4)

        comp_features.append({
            "competitor_count_3mi":      comp_3mi,
            "competitor_count_5mi":      comp_5mi,
            "competitor_density_score":  comp_density_score,
            "nearest_competitor_min":    nearest_comp_min,
            "nearest_brand_location_mi": round(nearest_brand_mi, 3),
            "cannibalization_overlap_pct": cannibalization_pct,
        })

    return comp_features


# ---------------------------------------------------------------------------
# True performance signal
# ---------------------------------------------------------------------------

def compute_true_performance(geo_features, comp_features, rng):
    """
    Build the ground-truth performance score using known weights.
    This is what the ML model must rediscover.
    Returns normalized scores [0,1] and raw mature check-in targets.
    """
    n = len(geo_features)
    scores = np.zeros(n)

    for i in range(n):
        g = geo_features[i]
        c = comp_features[i]

        # Normalize each driver to [0,1] range
        income_norm  = np.clip((g["median_household_income"] - 30_000) / 70_000, 0, 1)
        age_norm     = np.clip((g["pct_age_18_34"] - 0.10) / 0.45, 0, 1)
        comp_penalty = np.clip(c["competitor_density_score"], 0, 1)
        cann_penalty = c["cannibalization_overlap_pct"]
        retail_norm  = g["retail_density_score"]

        score = (
            SIGNAL_WEIGHTS["income_score"]            * income_norm  +
            SIGNAL_WEIGHTS["age_18_34_score"]         * age_norm     -
            SIGNAL_WEIGHTS["competition_penalty"]     * comp_penalty -
            SIGNAL_WEIGHTS["cannibalization_penalty"] * cann_penalty +
            SIGNAL_WEIGHTS["retail_density_score"]    * retail_norm
        )
        scores[i] = score

    # Normalize scores to [0,1]
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    # Map to realistic daily check-in range + noise
    low, high = CHECKIN_BASE_RANGE
    noise = rng.normal(0, (high - low) * 0.06, n)
    checkins = np.clip(low + scores * (high - low) + noise, low * 0.7, high * 1.1)

    return scores, checkins.round(0).astype(int)


# ---------------------------------------------------------------------------
# Gym master list
# ---------------------------------------------------------------------------

def build_gym_master(coords, addresses, geo_features, comp_features,
                     true_scores, mature_checkins, rng):
    """Assemble the gym_master.csv that mirrors a real chain export."""
    today     = date.today()
    min_open  = date(today.year - HISTORY_YEARS - 1, 1, 1)
    max_open  = date(today.year - 1, 6, 30)
    date_range_days = (max_open - min_open).days

    rows = []
    for i, ((cluster, lat, lon), address) in enumerate(zip(coords, addresses)):
        tier       = rng.choice(TIERS, p=TIER_WEIGHTS)
        sqft       = int(rng.integers(*SQFT_RANGE))
        n_amenities = rng.integers(2, 6)
        amenities  = list(rng.choice(AMENITIES_POOL, size=n_amenities, replace=False))
        open_days  = rng.integers(0, date_range_days)
        open_date  = min_open + timedelta(days=int(open_days))

        rows.append({
            "gym_id":               f"GYM_{i+1:03d}",
            "gym_name":             f"EOS {cluster} {i+1:02d}",
            "address":              address,
            "cluster":              cluster,
            "latitude":             lat,
            "longitude":            lon,
            "grand_opening_date":   open_date.isoformat(),
            "square_footage":       sqft,
            "tier":                 tier,
            "monthly_dues_base":    BASE_DUES[tier],
            "amenities":            "|".join(amenities),
            "status":               "open",
            # Geographic features (from Census + Places)
            **geo_features[i],
            # Competition features
            **comp_features[i],
            # Ground truth (NOT given to model as a feature — only as target)
            "_true_performance_score": round(float(true_scores[i]), 4),
            "_mature_daily_checkins":  int(mature_checkins[i]),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Daily check-in history
# ---------------------------------------------------------------------------

def build_checkin_history(gym_master_df, rng):
    """
    Generate 3 years of daily check-in records per gym.
    Patterns baked in:
      - Ramp-up: 0→100% over RAMP_UP_MONTHS months after opening
      - January spike: +35% in Jan (New Year's resolutions)
      - Summer dip: -10% June-August (Arizona heat)
      - Weekend dip: -20% vs weekday average
      - Monday spike: highest weekday
      - Random daily noise
    """
    today     = date.today()
    hist_start = date(today.year - HISTORY_YEARS, 1, 1)
    hist_end   = date(today.year, 1, 1)

    all_rows = []
    date_range = pd.date_range(hist_start, hist_end - timedelta(days=1), freq="D")

    for _, gym in gym_master_df.iterrows():
        open_date  = date.fromisoformat(gym["grand_opening_date"])
        mature_val = gym["_mature_daily_checkins"]

        for d in date_range:
            d_date = d.date()

            # Days since opening
            days_open = (d_date - open_date).days
            if days_open < 0:
                # Gym not open yet
                all_rows.append({
                    "gym_id":           gym["gym_id"],
                    "date":             d_date.isoformat(),
                    "checkin_count":    0,
                    "unique_members":   0,
                    "new_member_signups": 0,
                    "gym_was_open":     False,
                })
                continue

            # Ramp-up multiplier
            ramp_months = days_open / 30.44
            ramp = min(1.0, ramp_months / RAMP_UP_MONTHS)

            # Seasonal multiplier
            month = d.month
            if month == 1:
                seasonal = 1.35   # January resolution spike
            elif month in [2, 3]:
                seasonal = 1.10   # still elevated
            elif month in [6, 7, 8]:
                seasonal = 0.90   # Arizona summer dip
            elif month == 12:
                seasonal = 0.92   # holiday slowdown
            else:
                seasonal = 1.00

            # Day-of-week multiplier
            dow = d.dayofweek   # 0=Mon, 6=Sun
            dow_mult = {0: 1.10, 1: 1.05, 2: 1.00, 3: 1.05,
                        4: 1.08, 5: 0.85, 6: 0.78}[dow]

            # Base count
            base = mature_val * ramp * seasonal * dow_mult
            noise = rng.normal(0, base * 0.08)
            checkins = max(0, int(round(base + noise)))

            # Unique members ≈ 85-95% of check-ins (some double-tap same day)
            unique = max(0, int(checkins * rng.uniform(0.85, 0.95)))

            # New signups: higher early in ramp, tapers off
            signup_rate = max(0.005, 0.03 * (1 - ramp) + 0.005)
            new_signups = max(0, int(rng.poisson(unique * signup_rate)))

            all_rows.append({
                "gym_id":             gym["gym_id"],
                "date":               d_date.isoformat(),
                "checkin_count":      checkins,
                "unique_members":     unique,
                "new_member_signups": new_signups,
                "gym_was_open":       True,
            })

    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Generating synthetic EOS data")
    print("=" * 60)

    rng = np.random.default_rng(RANDOM_SEED)

    print(f"\n[1/5] Generating coordinates for {N_LOCATIONS} gyms...")
    coords = generate_coordinates()
    assert len(coords) == N_LOCATIONS, f"Expected {N_LOCATIONS}, got {len(coords)}"

    print("[2/5] Generating addresses and gym attributes...")
    addresses    = generate_addresses(coords, rng)
    geo_features = generate_geographic_features(coords, rng)
    comp_features = generate_competition_features(coords, rng)

    print("[3/5] Computing true performance signal...")
    true_scores, mature_checkins = compute_true_performance(
        geo_features, comp_features, rng
    )
    print(f"      Mature check-in range: {mature_checkins.min()} – {mature_checkins.max()}/day")

    print("[4/5] Building gym master list...")
    gym_master = build_gym_master(
        coords, addresses, geo_features, comp_features,
        true_scores, mature_checkins, rng
    )
    master_path = DATA_SYNTHETIC / "gym_master.csv"
    gym_master.to_csv(master_path, index=False)
    print(f"      Saved → {master_path}  ({len(gym_master)} rows)")

    print("[5/5] Building check-in history (this takes ~30 seconds)...")
    checkin_history = build_checkin_history(gym_master, rng)
    history_path = DATA_SYNTHETIC / "checkin_history.csv"
    checkin_history.to_csv(history_path, index=False)
    print(f"      Saved → {history_path}  ({len(checkin_history):,} rows)")

    # Save metadata so collaborators know what was generated
    meta = {
        "chain":          CHAIN_NAME,
        "n_locations":    N_LOCATIONS,
        "random_seed":    RANDOM_SEED,
        "signal_weights": SIGNAL_WEIGHTS,
        "history_years":  HISTORY_YEARS,
        "generated_on":   date.today().isoformat(),
        "files": {
            "gym_master":      str(master_path),
            "checkin_history": str(history_path),
        }
    }
    meta_path = DATA_SYNTHETIC / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✓ Metadata saved → {meta_path}")
    print("\nSynthetic data generation complete.")
    print(f"  Gyms:         {len(gym_master)}")
    print(f"  Check-in rows: {len(checkin_history):,}")
    print(f"  Date range:   {checkin_history['date'].min()} → {checkin_history['date'].max()}")


if __name__ == "__main__":
    main()