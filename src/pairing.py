"""
Build cross-year cluster pairs -- used twice:

  1. `--mode repeated` : repeated-survey pairs from the labels CSV alone.
     Near-identical locations surveyed in different rounds. Their label
     disagreement validates & fits the noise model (s^2). No images needed.

  2. `--mode delta-nn` / `--mode delta-grid` : the change (Delta) task dataset.
     Same matching, but restricted to clusters with images on disk
     (index.parquet) and annotated with split columns + var_a_delta.

Jitter-aware matching (DHS coordinates are displaced up to 2 km urban /
10 km rural): only same-urban-status clusters are paired, nearest neighbour
within PAIR_RADIUS_*_KM, unique matching per year-pair (greedy by distance).
`delta-grid` instead aggregates clusters to GRID_CELL_DEG cells per year
(n-weighted mean label, pooled n) which averages the jitter out; the cell
member closest to the cell centroid provides the image.

Split columns on delta pairs:
  split_time    : later year <= 2012 train, 2013-2014 val, >= 2015 test
  split_country : the official SustainBench country split (both members share
                  a country by construction)

Usage:
    python -m src.pairing --mode repeated
    python -m src.pairing --mode delta-nn
    python -m src.pairing --mode delta-grid
"""
from __future__ import annotations

import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config
from .noise_model import attach_n, n_column
from .utils import get_logger, npz_path_for

log = get_logger()

KM_PER_DEG = 111.32


def _load_clusters(target: str, require_image: bool) -> pd.DataFrame:
    df = pd.read_csv(config.LABELS_CSV)
    df = df[df[target].notna() & df[n_column(target)].notna()].copy()
    df = attach_n(df, target)
    df["urban01"] = (df["urban"].astype(str).str.upper().str[0] == "U")
    if require_image:
        df["npz_path"] = df["DHSID_EA"].map(lambda d: str(npz_path_for(d)))
        on_disk = df["npz_path"].map(os.path.exists)
        log.info("images on disk: %d / %d", int(on_disk.sum()), len(df))
        df = df[on_disk].copy()
    return df.reset_index(drop=True)


def _match_year_pair(g1: pd.DataFrame, g2: pd.DataFrame,
                     radius_km: float) -> list[tuple[int, int, float]]:
    """Greedy unique nearest-neighbour matching between two survey rounds."""
    lat0 = np.deg2rad(pd.concat([g1["lat"], g2["lat"]]).mean())
    def xy(g):
        return np.column_stack([g["lon"].values * KM_PER_DEG * np.cos(lat0),
                                g["lat"].values * KM_PER_DEG])
    p1, p2 = xy(g1), xy(g2)
    tree = cKDTree(p2)
    dist, j = tree.query(p1, k=1, distance_upper_bound=radius_km)
    cand = [(d, i, jj) for i, (d, jj) in enumerate(zip(dist, j))
            if np.isfinite(d)]
    cand.sort()
    used1, used2, out = set(), set(), []
    for d, i, jj in cand:
        if i in used1 or jj in used2:
            continue
        used1.add(i)
        used2.add(jj)
        out.append((i, jj, float(d)))
    return out


def build_pairs(df: pd.DataFrame, target: str,
                min_gap: int = config.PAIR_MIN_YEAR_GAP) -> pd.DataFrame:
    rows = []
    for (cname, urban01), g in df.groupby(["cname", "urban01"]):
        radius = (config.PAIR_RADIUS_URBAN_KM if urban01
                  else config.PAIR_RADIUS_RURAL_KM)
        years = sorted(g["year"].unique())
        for y1, y2 in combinations(years, 2):
            if y2 - y1 < min_gap:
                continue
            g1 = g[g["year"] == y1].reset_index(drop=True)
            g2 = g[g["year"] == y2].reset_index(drop=True)
            for i, jj, d in _match_year_pair(g1, g2, radius):
                r1, r2 = g1.iloc[i], g2.iloc[jj]
                rows.append({
                    "cname": cname, "urban": "U" if urban01 else "R",
                    "year1": y1, "year2": y2, "gap": y2 - y1, "dist_km": d,
                    "DHSID_EA1": r1["DHSID_EA"], "DHSID_EA2": r2["DHSID_EA"],
                    "lat": (r1["lat"] + r2["lat"]) / 2,
                    "lon": (r1["lon"] + r2["lon"]) / 2,
                    "y1": r1[target], "y2": r2[target],
                    "n1": r1["n_hh"], "n2": r2["n_hh"],
                    "npz_path1": r1.get("npz_path", ""),
                    "npz_path2": r2.get("npz_path", ""),
                })
    pairs = pd.DataFrame(rows)
    log.info("built %d pairs (%d countries, gaps %d-%d yrs)", len(pairs),
             pairs["cname"].nunique() if len(pairs) else 0,
             pairs["gap"].min() if len(pairs) else 0,
             pairs["gap"].max() if len(pairs) else 0)
    return pairs


def build_grid_pairs(df: pd.DataFrame, target: str,
                     cell_deg: float = config.GRID_CELL_DEG,
                     min_gap: int = config.PAIR_MIN_YEAR_GAP) -> pd.DataFrame:
    """Aggregate clusters to grid cells per year, pair cell-years."""
    df = df.copy()
    df["cell_lat"] = np.floor(df["lat"] / cell_deg).astype(int)
    df["cell_lon"] = np.floor(df["lon"] / cell_deg).astype(int)

    def agg(g):
        w = g["n_hh"].values
        i_rep = np.argmin((g["lat"] - g["lat"].mean()) ** 2
                          + (g["lon"] - g["lon"].mean()) ** 2)
        return pd.Series({
            "y": float(np.average(g[target].values, weights=w)),
            "n_eff": float(w.sum()),
            "n_clusters": len(g),
            "rep_DHSID": g["DHSID_EA"].iloc[i_rep],
            "rep_npz": g["npz_path"].iloc[i_rep] if "npz_path" in g else "",
            "lat": float(g["lat"].mean()), "lon": float(g["lon"].mean()),
            "urban": g["urban"].astype(str).str.upper().str[0].mode()[0],
        })

    cells = (df.groupby(["cname", "cell_lat", "cell_lon", "year"])
               .apply(agg, include_groups=False).reset_index())
    rows = []
    for (cname, cla, clo), g in cells.groupby(["cname", "cell_lat", "cell_lon"]):
        g = g.sort_values("year")
        for a, b in combinations(range(len(g)), 2):
            r1, r2 = g.iloc[a], g.iloc[b]
            if r2["year"] - r1["year"] < min_gap:
                continue
            rows.append({
                "cname": cname, "urban": r1["urban"],
                "year1": int(r1["year"]), "year2": int(r2["year"]),
                "gap": int(r2["year"] - r1["year"]), "dist_km": 0.0,
                "DHSID_EA1": r1["rep_DHSID"], "DHSID_EA2": r2["rep_DHSID"],
                "lat": r1["lat"], "lon": r1["lon"],
                "y1": r1["y"], "y2": r2["y"],
                "n1": r1["n_eff"], "n2": r2["n_eff"],
                "npz_path1": r1["rep_npz"], "npz_path2": r2["rep_npz"],
            })
    pairs = pd.DataFrame(rows)
    log.info("grid route: %d cell pairs", len(pairs))
    return pairs


def annotate_delta(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add dy, split columns and sensor-era tag (var_a_delta comes later,
    once s^2 is fitted -- train_delta joins it from s2_estimates.json)."""
    pairs = pairs.copy()
    pairs["dy"] = pairs["y2"] - pairs["y1"]
    y2 = pairs["year2"]
    pairs["split_time"] = np.where(y2 <= 2012, "train",
                          np.where(y2 <= config.DELTA_TRAIN_MAX_YEAR, "val",
                                   "test"))
    pairs["split_country"] = pairs["cname"].map(config.COUNTRY_TO_SPLIT)
    v = config.VIIRS_FROM_YEAR
    pairs["era"] = np.where((pairs["year1"] < v) & (pairs["year2"] < v), "dmsp",
                   np.where((pairs["year1"] >= v) & (pairs["year2"] >= v),
                            "viirs", "cross"))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Build cross-year cluster pairs")
    ap.add_argument("--mode", required=True,
                    choices=["repeated", "delta-nn", "delta-grid"])
    ap.add_argument("--target", default=config.TARGET)
    args = ap.parse_args()

    require_image = args.mode.startswith("delta")
    df = _load_clusters(args.target, require_image)
    log.info("clusters available for pairing: %d", len(df))

    if args.mode == "delta-grid":
        pairs = build_grid_pairs(df, args.target)
    else:
        pairs = build_pairs(df, args.target)

    if args.mode.startswith("delta"):
        pairs = annotate_delta(pairs)
        log.info("split_time counts:\n%s",
                 pairs["split_time"].value_counts().to_string())
        log.info("era counts:\n%s", pairs["era"].value_counts().to_string())

    out = config.OUTPUT_DIR / f"pairs_{args.mode}.parquet"
    pairs.to_parquet(out, index=False)
    log.info("wrote %d pairs -> %s", len(pairs), out)


if __name__ == "__main__":
    main()
