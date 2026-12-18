"""Shooter concentration: how few players take the attempts in a distance band."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class ConcentrationTable:
    """Per-shooter attempts and makes, one row per shooter ID.

    Rows are sorted by attempts descending; ties break by display name, then by ID.
    ``ids`` holds the shooter IDs the rows were grouped on and ``names`` the display
    name for each, in the same order.
    """

    ids: tuple[str, ...]
    names: tuple[str, ...]
    attempts: NDArray[np.int64]
    makes: NDArray[np.int64]
    share: NDArray[np.float64]
    cumulative_share: NDArray[np.float64]


def latest_season_labels(
    shooter_ids: ArrayLike, shooter_names: ArrayLike, seasons: ArrayLike
) -> dict[str, str]:
    """Display name per shooter ID: the name on that ID's rows in its latest season.

    Season labels must sort in time order as strings, as ``"2020-21"`` and ``"2021-22"``
    do. If an ID carries two names within its latest season, the one that sorts last wins.
    """
    ids = np.asarray(shooter_ids, dtype=np.str_)
    names = np.asarray(shooter_names, dtype=np.str_)
    ss = np.asarray(seasons, dtype=np.str_)
    if not (ids.shape == names.shape == ss.shape) or ids.ndim != 1:
        raise ValueError("shooter_ids, shooter_names and seasons must be 1-D and equal length")
    order = np.lexsort((names, ss, ids))  # by ID, then season, then name
    ids, names = ids[order], names[order]
    last = np.ones(len(ids), dtype=bool)
    last[:-1] = ids[1:] != ids[:-1]
    return dict(zip(ids[last].tolist(), names[last].tolist(), strict=True))


def shooter_concentration(
    shooter_ids: ArrayLike,
    made: ArrayLike,
    *,
    labels: Mapping[str, str] | None = None,
) -> ConcentrationTable:
    """Tabulate attempts, makes and attempt share per shooter ID.

    Group on a stable ID, never on a display name: the source spells some players two ways
    across seasons. ``labels`` maps an ID to the name to show, for example the output of
    :func:`latest_season_labels`; an ID missing from ``labels`` is shown as the ID itself.
    """
    ids = np.asarray(shooter_ids, dtype=np.str_)
    m = np.asarray(made, dtype=bool)
    if ids.shape != m.shape or ids.ndim != 1:
        raise ValueError("shooter_ids and made must be 1-D arrays of equal length")
    uniq, inverse = np.unique(ids, return_inverse=True)
    attempts = np.bincount(inverse, minlength=len(uniq)).astype(np.int64)
    makes = np.bincount(inverse, weights=m.astype(np.float64), minlength=len(uniq)).astype(np.int64)
    uniq_list = [str(u) for u in uniq]
    shown = [labels.get(u, u) if labels is not None else u for u in uniq_list]
    order = np.lexsort((uniq, np.asarray(shown, dtype=np.str_), -attempts))
    attempts, makes = attempts[order], makes[order]
    total = int(attempts.sum())
    share = attempts / total if total else np.zeros(len(attempts), dtype=np.float64)
    return ConcentrationTable(
        ids=tuple(uniq_list[i] for i in order),
        names=tuple(shown[i] for i in order),
        attempts=attempts,
        makes=makes,
        share=share.astype(np.float64),
        cumulative_share=np.cumsum(share).astype(np.float64),
    )


def top_share(table: ConcentrationTable, k: int) -> float:
    """Share of all attempts taken by the ``k`` most frequent shooters."""
    if k <= 0 or len(table.ids) == 0:
        return 0.0
    return float(table.cumulative_share[min(k, len(table.ids)) - 1])
