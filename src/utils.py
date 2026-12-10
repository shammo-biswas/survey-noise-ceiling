"""Small shared helpers: seeding, npz loading, DHSID parsing, logging."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np

from . import config


def get_logger(name: str = "sustainbench") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                                         datefmt="%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_npz(path: str | Path) -> np.ndarray:
    """Load a single cluster image -> float32 array (8, 255, 255)."""
    with np.load(path) as d:
        return d[config.NPZ_KEY].astype(np.float32)


def country_from_dhsid(dhsid: str) -> str:
    """'AL-2008-5#-00000001' -> 'AL'."""
    return dhsid.split("-", 1)[0]


def survey_from_dhsid(dhsid: str) -> str:
    """'AL-2008-5#-00000001' -> 'AL-2008-5#' (the sub-folder name)."""
    return dhsid.rsplit("-", 1)[0]


def npz_path_for(dhsid: str) -> Path:
    """Expected on-disk path of a cluster's npz inside EXTRACTED_DIR."""
    return config.EXTRACTED_DIR / survey_from_dhsid(dhsid) / f"{dhsid}.npz"


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)
