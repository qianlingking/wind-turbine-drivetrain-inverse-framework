"""Frozen five-mass constants shared by the standalone baseline wrappers."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

J = np.array([35.0e6, 0.8e6, 0.7e6, 0.6e6, 5.0e6], dtype=float)
# Reference coordinate used in the archived PINN and B3 implementations.
K0 = np.array([160.0e6, 140.0e6, 120.0e6, 100.0e6], dtype=float)
C = np.array([4.8e6, 4.2e6, 3.6e6, 3.0e6], dtype=float)
DATA = Path(__file__).resolve().parent
OUT = DATA / "unused_library_output"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()
