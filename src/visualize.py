"""
Quick sanity-check visualisation: dump an RGB + nightlights preview of a few
clusters to outputs/plots/samples.png. Handy to confirm band order/scaling.

Usage:  python -m src.visualize --n 6
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .utils import load_npz


def _stretch(img):
    lo, hi = np.percentile(img, [2, 98])
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = pd.read_parquet(config.INDEX_PARQUET)
    sample = index.sample(min(args.n, len(index)), random_state=config.SEED)

    fig, axes = plt.subplots(len(sample), 2, figsize=(6, 3 * len(sample)))
    if len(sample) == 1:
        axes = axes[None, :]
    for ax_row, (_, row) in zip(axes, sample.iterrows()):
        x = load_npz(row["npz_path"])
        rgb = np.stack([_stretch(x[b]) for b in config.RGB_BANDS], axis=-1)
        ax_row[0].imshow(rgb)
        ax_row[0].set_title(f"{row['DHSID_EA']}\n{config.TARGET}={row[config.TARGET]:.2f}",
                            fontsize=8)
        ax_row[0].axis("off")
        ax_row[1].imshow(_stretch(x[config.NIGHTLIGHTS_BAND]), cmap="inferno")
        ax_row[1].set_title("nightlights", fontsize=8)
        ax_row[1].axis("off")
    fig.tight_layout()
    out = config.PLOTS_DIR / "samples.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
