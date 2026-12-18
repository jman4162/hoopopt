"""Shooter concentration: how few players take the attempts in a distance band."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class ConcentrationTable:
    """Per-shooter attempts and makes, sorted by attempts descending, ties by name."""

    names: tuple[str, ...]
    attempts: NDArray[np.int64]
    makes: NDArray[np.int64]
    share: NDArray[np.float64]
    cumulative_share: NDArray[np.float64]


def shooter_concentration(shooter_names: ArrayLike, made: ArrayLike) -> ConcentrationTable:
    """Tabulate attempts, makes and attempt share per shooter name."""
    names = np.asarray(shooter_names, dtype=np.str_)
    m = np.asarray(made, dtype=bool)
    if names.shape != m.shape or names.ndim != 1:
        raise ValueError("shooter_names and made must be 1-D arrays of equal length")
    uniq, inverse = np.unique(names, return_inverse=True)
    attempts = np.bincount(inverse, minlength=len(uniq)).astype(np.int64)
    makes = np.bincount(inverse, weights=m.astype(np.float64), minlength=len(uniq)).astype(np.int64)
    # np.unique sorts names, so a stable sort on -attempts breaks ties by name.
    order = np.argsort(-attempts, kind="stable")
    attempts, makes = attempts[order], makes[order]
    total = int(attempts.sum())
    share = attempts / total if total else np.zeros(len(attempts), dtype=np.float64)
    return ConcentrationTable(
        names=tuple(str(n) for n in uniq[order]),
        attempts=attempts,
        makes=makes,
        share=share.astype(np.float64),
        cumulative_share=np.cumsum(share).astype(np.float64),
    )


def top_share(table: ConcentrationTable, k: int) -> float:
    """Share of all attempts taken by the ``k`` most frequent shooters."""
    if k <= 0 or len(table.names) == 0:
        return 0.0
    return float(table.cumulative_share[min(k, len(table.names)) - 1])
