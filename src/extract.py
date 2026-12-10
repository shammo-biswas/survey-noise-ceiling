"""
Step 1 -- extract the raw *.tar.gz archives into per-survey npz folders.

The SustainBench satellite download ships as a handful of large gzip tarballs
(alphabetical chunks of countries). This unpacks them into EXTRACTED_DIR. It is
safe to re-run: archives whose contents already appear on disk are skipped.

Usage:
    python -m src.extract                 # extract every archive in RAW_DIR
    python -m src.extract --only TD_ZW    # extract archives matching a pattern
    python -m src.extract --list          # just list archives, do nothing
"""
from __future__ import annotations

import argparse
import subprocess
import tarfile
from pathlib import Path

from . import config
from .utils import get_logger

log = get_logger()


def find_archives() -> list[Path]:
    return sorted(config.RAW_DIR.glob("*.tar.gz"))


def _first_member_dir(archive: Path) -> str | None:
    """Cheaply read the first entry's top folder without scanning the whole tar."""
    try:
        with tarfile.open(archive, "r:gz") as tf:
            m = tf.next()
            while m is not None:
                name = m.name.lstrip("./")
                if "/" in name:
                    return name.split("/", 1)[0]
                m = tf.next()
    except Exception as e:  # noqa: BLE001
        log.warning("could not peek %s: %s", archive.name, e)
    return None


def extract_archive(archive: Path) -> None:
    config.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    top = _first_member_dir(archive)
    if top and (config.EXTRACTED_DIR / top).exists():
        n = len(list((config.EXTRACTED_DIR / top).glob("*.npz")))
        log.info("skip %s -- '%s' already extracted (%d npz)", archive.name, top, n)
        return
    log.info("extracting %s -> %s", archive.name, config.EXTRACTED_DIR)
    # Use the system `tar` (much faster than Python's tarfile for big gzips).
    subprocess.run(
        ["tar", "-xzf", str(archive), "-C", str(config.EXTRACTED_DIR)],
        check=True,
    )
    log.info("done %s", archive.name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract SustainBench tar.gz archives")
    ap.add_argument("--only", default=None,
                    help="substring filter on archive filename, e.g. TD_ZW")
    ap.add_argument("--list", action="store_true", help="list archives and exit")
    args = ap.parse_args()

    archives = find_archives()
    if args.only:
        archives = [a for a in archives if args.only in a.name]

    if not archives:
        log.warning("no archives found in %s", config.RAW_DIR)
        return

    total_gb = sum(a.stat().st_size for a in archives) / 1e9
    log.info("found %d archive(s), %.1f GB total", len(archives), total_gb)
    for a in archives:
        log.info("  %s (%.1f GB)", a.name, a.stat().st_size / 1e9)
    if args.list:
        return

    for a in archives:
        extract_archive(a)

    n = sum(1 for _ in config.EXTRACTED_DIR.rglob("*.npz"))
    log.info("extraction complete -- %d npz files in %s", n, config.EXTRACTED_DIR)


if __name__ == "__main__":
    main()
