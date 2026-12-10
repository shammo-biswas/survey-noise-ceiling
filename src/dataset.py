"""
PyTorch Dataset for the multispectral cluster images.

Reads npz on the fly, selects the configured bands, standardises per band using
the cached train-split stats, and applies light augmentation (train only).
Targets are normalised to zero-mean/unit-std (stats from train) for stable
regression; predictions are de-normalised back before evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config
from .utils import load_json, load_npz


class ClusterImageDataset(Dataset):
    def __init__(self, index: pd.DataFrame, split: str, target: str,
                 bands, crop_size: int, train_aug: bool,
                 band_mean, band_std, y_mean: float, y_std: float):
        self.df = index[index["split"] == split].reset_index(drop=True)
        self.split = split
        self.target = target
        self.bands = list(bands)
        self.crop = crop_size
        self.train_aug = train_aug
        self.bm = np.asarray(band_mean, dtype=np.float32)[self.bands][:, None, None]
        self.bs = np.asarray(band_std, dtype=np.float32)[self.bands][:, None, None]
        self.y_mean = y_mean
        self.y_std = y_std

    def __len__(self):
        return len(self.df)

    def _crop(self, x: np.ndarray) -> np.ndarray:
        _, h, w = x.shape
        c = self.crop
        if h <= c:
            return x
        if self.train_aug:
            top = np.random.randint(0, h - c + 1)
            left = np.random.randint(0, w - c + 1)
        else:
            top = (h - c) // 2
            left = (w - c) // 2
        return x[:, top:top + c, left:left + c]

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = load_npz(row["npz_path"])[self.bands]          # (C, 255, 255)
        x = self._crop(x)
        x = (x - self.bm) / self.bs                        # standardise
        if self.train_aug:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :]
        x = np.ascontiguousarray(x)
        y = (float(row[self.target]) - self.y_mean) / self.y_std
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32), i


class ClusterImageUQDataset(ClusterImageDataset):
    """ClusterImageDataset that also yields the survey-design variance var_a.

    The index must carry `var_a` (original label units); it is returned in
    z-scored target units (divided by y_std^2) to match the normalised loss.
    """

    def __getitem__(self, i):
        x, y, _ = super().__getitem__(i)
        var_a = float(self.df.iloc[i]["var_a"]) / (self.y_std ** 2)
        return x, y, torch.tensor(var_a, dtype=torch.float32), i


class PairImageDataset(Dataset):
    """Bi-temporal pairs for the change task.

    `pairs` needs columns: npz_path1, npz_path2, dy (= y2 - y1), var_a_delta,
    split (whichever split scheme the caller selected). Images share one
    normalisation; dy is z-scored with (dy_mean, dy_std) from the train pairs.
    """

    def __init__(self, pairs: pd.DataFrame, split: str, bands, crop_size: int,
                 train_aug: bool, band_mean, band_std,
                 dy_mean: float, dy_std: float):
        self.df = pairs[pairs["split"] == split].reset_index(drop=True)
        self.split = split
        self.bands = list(bands)
        self.crop = crop_size
        self.train_aug = train_aug
        self.bm = np.asarray(band_mean, dtype=np.float32)[self.bands][:, None, None]
        self.bs = np.asarray(band_std, dtype=np.float32)[self.bands][:, None, None]
        self.dy_mean = dy_mean
        self.dy_std = dy_std

    def __len__(self):
        return len(self.df)

    def _one(self, path: str) -> np.ndarray:
        x = load_npz(path)[self.bands]
        _, h, w = x.shape
        c = self.crop
        if h > c:
            if self.train_aug:
                top = np.random.randint(0, h - c + 1)
                left = np.random.randint(0, w - c + 1)
            else:
                top = left = (h - c) // 2
            x = x[:, top:top + c, left:left + c]
        x = (x - self.bm) / self.bs
        if self.train_aug:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :]
        return np.ascontiguousarray(x)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x1 = torch.from_numpy(self._one(row["npz_path1"]))
        x2 = torch.from_numpy(self._one(row["npz_path2"]))
        dy = (float(row["dy"]) - self.dy_mean) / self.dy_std
        var_a = float(row["var_a_delta"]) / (self.dy_std ** 2)
        return x1, x2, torch.tensor(dy, dtype=torch.float32), \
            torch.tensor(var_a, dtype=torch.float32), i


def make_norm(index: pd.DataFrame, target: str):
    """Return band_mean, band_std (len 8) and target mean/std (train split)."""
    stats = load_json(config.NORM_STATS_JSON)
    band_mean, band_std = stats["mean"], stats["std"]
    tr = index[index["split"] == "train"]
    if len(tr) == 0:
        tr = index
    y_mean = float(tr[target].mean())
    y_std = float(tr[target].std() + 1e-6)
    return band_mean, band_std, y_mean, y_std
