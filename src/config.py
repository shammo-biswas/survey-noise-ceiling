"""
Central configuration for the SustainBench DHS satellite poverty pipeline.

Everything that you might want to tweak between experiments lives here so the
rest of the code stays generic. Paths, the train/val/test country split, band
definitions and the regression target are all defined in one place.

You can override any path with an environment variable (handy when moving the
dataset around) -- see the `os.environ.get(...)` calls below.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Where the raw download lives (the *.tar.gz archives + dhs_final_labels.csv) and
# the other external data (GADM boundaries, SustainBench LSMS, LSMS-ISA Nigeria).
# Default: ./data next to the code; override with SB_RAW_DIR.
RAW_DIR = Path(os.environ.get("SB_RAW_DIR", str(Path(__file__).resolve().parent.parent / "data")))

# Where archives get extracted to: one sub-folder per survey, e.g.
#   extracted/TD-2014-7#/TD-2014-7#-00000001.npz
EXTRACTED_DIR = Path(os.environ.get("SB_EXTRACTED_DIR", str(RAW_DIR / "extracted")))

# Pipeline outputs (index, feature cache, model checkpoints, metrics, plots).
# Kept next to the code by default so the big dataset disk stays clean.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.environ.get("SB_OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))

LABELS_CSV = RAW_DIR / "dhs_final_labels.csv"

# Derived output paths
INDEX_PARQUET = OUTPUT_DIR / "index.parquet"          # cluster index + split
FEATURES_PARQUET = OUTPUT_DIR / "features.parquet"    # summary-stat features
NORM_STATS_JSON = OUTPUT_DIR / "band_norm_stats.json" # per-band mean/std
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"

for _d in (OUTPUT_DIR, MODELS_DIR, METRICS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Satellite image layout
# --------------------------------------------------------------------------- #
# Each .npz has a single key "x" of shape (8, 255, 255), bands-first.
NPZ_KEY = "x"
IMG_SIZE = 255
N_BANDS = 8

# Band order as documented by SustainBench.
BAND_NAMES = ["BLUE", "GREEN", "RED", "SWIR1", "SWIR2", "TEMP", "NIR", "NIGHTLIGHTS"]
RGB_BANDS = [2, 1, 0]          # RED, GREEN, BLUE -> for visualisation
NIGHTLIGHTS_BAND = 7

# Nightlights sensor switched in 2012: <=2011 DMSP, >=2012 VIIRS. They are NOT
# directly comparable; we expose the survey year so models/eval can stratify.
VIIRS_FROM_YEAR = 2012

# --------------------------------------------------------------------------- #
# Regression target(s)
# --------------------------------------------------------------------------- #
# Primary focus: poverty == cluster-level asset wealth index (SDG 1).
# Switch TARGET to any of the columns below to benchmark a different SDG task.
TARGET = os.environ.get("SB_TARGET", "asset_index")

ALL_TARGETS = [
    "asset_index",       # SDG 1  - poverty (PRIMARY)
    "water_index",       # SDG 6  - clean water
    "sanitation_index",  # SDG 6  - sanitation
    "women_edu",         # SDG 4  - education
    "women_bmi",         # SDG 3  - health
    "under5_mort",       # SDG 3  - child mortality
]

# --------------------------------------------------------------------------- #
# Country-based train/val/test split (from the SustainBench paper).
# Splitting by country guarantees no spatial leakage between splits.
# --------------------------------------------------------------------------- #
TRAIN_COUNTRIES = [
    "AL", "BD", "CD", "CM", "GH", "GU", "HN", "IA", "ID", "JO", "KE", "KM",
    "LB", "LS", "MA", "MB", "MD", "MM", "MW", "MZ", "NG", "NI", "PE", "PH",
    "SN", "TG", "TJ", "UG", "ZM", "ZW",
]
VAL_COUNTRIES = [
    "BF", "BJ", "BO", "CO", "DR", "GA", "GN", "GY", "HT", "NM", "SL", "TD", "TZ",
]
TEST_COUNTRIES = [
    "AM", "AO", "BU", "CI", "EG", "ET", "KH", "KY", "ML", "NP", "PK", "RW", "SZ",
]

COUNTRY_TO_SPLIT = {
    **{c: "train" for c in TRAIN_COUNTRIES},
    **{c: "val" for c in VAL_COUNTRIES},
    **{c: "test" for c in TEST_COUNTRIES},
}

# Split scheme for the level task. "country" = the official SustainBench
# spatial split (no spatial leakage). "time" = temporal held-out (train survey
# year <= 2013, val 2014, test >= 2015) -- a test of
# TEMPORAL generalisation for the level task (complements the country split).
SPLIT_SCHEME = os.environ.get("SB_SPLIT_SCHEME", "country")
TIME_SPLIT_TRAIN_MAX = 2013
TIME_SPLIT_VAL_MAX = 2014

# --------------------------------------------------------------------------- #
# Survey-design noise model (SG-UQ-Change)
# --------------------------------------------------------------------------- #
# Per-cluster household counts in the labels CSV, one per target. These are the
# n_* that anchor the aleatoric variance sigma_a^2(n) = s^2 / n.
N_HH_COLUMN = {
    "asset_index": "n_asset",
    "water_index": "n_water",
    "sanitation_index": "n_sanitation",
    "women_edu": "n_women_edu",
    "women_bmi": "n_women_bmi",
    "under5_mort": "n_under5_mort",
}

# s^2 = within-cluster household variance of the asset index.
# Estimation routes:
#   "prior"  : per-cluster s^2 from outputs/s2_estimates.json, produced by
#              src.estimate_s2 (within-stratum variance-components estimator on
#              the labels CSV -- the primary, labels-only route). Falls back to
#              S2_PRIOR if that file is absent.
#   "fixed1" : constant s^2 = 1 (scale-free ablation baseline)
#   "dhs"    : exact per-cluster s^2 from DHS microdata HV271
#              (RAW_DIR/dhs_s2.csv; needs registration; for camera-ready)
S2_ROUTE = os.environ.get("SB_S2_ROUTE", "prior")
S2_PRIOR = 2.3          # fallback only; empirical within-stratum estimate ~2.3
S2_SHRINKAGE_K = 30.0   # pseudo-count for shrinking group estimates to global

# Repeated-survey pairing (for validating the noise model from labels alone) and
# for building the Delta (change) task. DHS displacement policy: urban 0-2 km,
# rural 0-5 km with a random 1% displaced up to 10 km -- so 5 km is the correct
# rural matching radius (10 km was too loose; kept for sensitivity runs).
PAIR_RADIUS_URBAN_KM = 2.0
PAIR_RADIUS_RURAL_KM = 5.0

# Design-effect sensitivity: sigma_a^2 = DEFF * s^2 / n. Our within-stratum
# slope already absorbs the AVERAGE design effect (it fits empirical dispersion
# vs 1/n), so DEFF=1 is the calibrated default; sweep e.g. 0.75/1.5 to bound
# heterogeneous-DEFF risk. Exact n_eff = (sum w)^2 / sum w^2 needs microdata.
DEFF = float(os.environ.get("SB_DEFF", "1.0"))
PAIR_MIN_YEAR_GAP = 3           # min years between the two surveys of a pair
GRID_CELL_DEG = 0.1             # ~11 km grid for the aggregation pairing route

# Time-based split for the change task: pairs whose LATER survey is <= 2014
# train, >= 2015 test (per-decade / per-sensor-era breakdowns in evaluate).
DELTA_TRAIN_MAX_YEAR = 2014

# Uncertainty evaluation
COVERAGE_LEVEL = 0.90           # nominal central-interval coverage we report
ECE_BINS = 15
SPARSIFICATION_STEPS = 20

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = int(os.environ.get("SB_SEED", "42"))


@dataclass
class CNNConfig:
    """Hyper-parameters for the deep (ResNet) baseline."""
    backbone: str = "resnet18"      # resnet18 | resnet50
    pretrained: bool = True         # init RGB weights from ImageNet
    epochs: int = 15
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 6
    crop_size: int = 224            # random/center crop fed to the network
    use_nightlights: bool = True    # include band 7
    bands: list[int] = field(default_factory=lambda: list(range(N_BANDS)))
    amp: bool = True                # mixed precision
    early_stop_patience: int = 5


CNN = CNNConfig()
