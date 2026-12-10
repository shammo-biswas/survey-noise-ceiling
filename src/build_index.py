"""
Step 2 -- build the cluster index.

Joins the DHS label CSV with the npz files actually present on disk, attaches
the train/val/test split (by country), and writes a single tidy parquet that
every downstream step consumes. Working off this index means the rest of the
pipeline never has to scan the (huge) image directory again, and it runs fine on
a *partial* extraction -- only clusters whose npz exists are kept.

Output columns:
    DHSID_EA, cname, year, lat, lon, urban, split, npz_path, <all label cols>

Usage:
    python -m src.build_index
    python -m src.build_index --require-image    # drop rows with no npz on disk
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .utils import get_logger, npz_path_for

log = get_logger()


def load_labels() -> pd.DataFrame:
    df = pd.read_csv(config.LABELS_CSV)
    log.info("labels: %d rows, %d countries", len(df), df["cname"].nunique())
    return df


def attach_split(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if config.SPLIT_SCHEME == "time":
        # temporal held-out: tests generalisation to FUTURE surveys
        yr = df["year"]
        df["split"] = np.where(yr <= config.TIME_SPLIT_TRAIN_MAX, "train",
                      np.where(yr <= config.TIME_SPLIT_VAL_MAX, "val", "test"))
        log.info("TIME split: train<=%d, val=%d, test>=%d",
                 config.TIME_SPLIT_TRAIN_MAX, config.TIME_SPLIT_VAL_MAX,
                 config.TIME_SPLIT_VAL_MAX + 1)
        return df
    df["split"] = df["cname"].map(config.COUNTRY_TO_SPLIT)
    unknown = df.loc[df["split"].isna(), "cname"].unique()
    if len(unknown):
        log.warning("%d countries not in any split (dropped): %s",
                    len(unknown), sorted(unknown))
    return df.dropna(subset=["split"])


def attach_image_paths(df: pd.DataFrame, require_image: bool) -> pd.DataFrame:
    df = df.copy()
    paths = df["DHSID_EA"].map(lambda d: npz_path_for(d))
    df["npz_path"] = paths.map(str)
    df["has_image"] = paths.map(lambda p: p.exists())
    n_have = int(df["has_image"].sum())
    log.info("images on disk: %d / %d clusters", n_have, len(df))
    if require_image:
        df = df[df["has_image"]].copy()
    return df


def build(require_image: bool = True, target: str = config.TARGET) -> pd.DataFrame:
    df = load_labels()
    df = attach_split(df)
    df = attach_image_paths(df, require_image=require_image)

    # Keep only clusters that have a label for the chosen target.
    before = len(df)
    df = df[df[target].notna()].copy()
    log.info("target '%s': kept %d / %d clusters with a non-null label",
             target, len(df), before)

    df = df.reset_index(drop=True)
    config.INDEX_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.INDEX_PARQUET, index=False)
    log.info("wrote index -> %s", config.INDEX_PARQUET)

    # Report split coverage for the target.
    summary = (df.groupby("split")
                 .agg(clusters=("DHSID_EA", "size"),
                      countries=("cname", "nunique"),
                      target_mean=(target, "mean"),
                      target_std=(target, "std"))
                 .reindex(["train", "val", "test"]))
    log.info("split summary for target '%s':\n%s", target, summary.to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the cluster index parquet")
    ap.add_argument("--require-image", action="store_true", default=True,
                    help="keep only clusters whose npz exists on disk (default)")
    ap.add_argument("--all-rows", dest="require_image", action="store_false",
                    help="keep label rows even without an image on disk")
    ap.add_argument("--target", default=config.TARGET)
    args = ap.parse_args()
    build(require_image=args.require_image, target=args.target)


if __name__ == "__main__":
    main()
