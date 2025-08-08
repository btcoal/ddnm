"""Shared utilities for DDNM implementation.

Placeholders for data preparation and math helpers.
"""
from __future__ import annotations
from typing import Iterable
import numpy as np


def ensure_1d(array_like: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(array_like), dtype=float).reshape(-1)
    return arr
