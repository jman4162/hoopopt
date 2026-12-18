"""Plain-array containers shared by the model and plotting code (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

from hoopopt.geometry import distance_ft as _distance_ft


@dataclass(frozen=True)
class ShotArrays:
    """Shots as parallel numpy arrays.

    ``game`` and ``shooter`` are dense integer codes assigned by one conversion (one
    ``to_shot_arrays`` or ``synthetic_shots`` call). They are valid within that object and
    the objects ``select`` derives from it; another conversion may give the same player a
    different code. ``game_id`` and ``shooter_id`` are the source's stable string IDs and
    are the keys to join or group on across conversions. ``shooter_name`` is the display
    name on each row, which can differ between seasons for one ``shooter_id``.
    """

    x_ft: NDArray[np.float64]
    y_ft: NDArray[np.float64]
    made: NDArray[np.bool_]
    is_three: NDArray[np.bool_]
    game: NDArray[np.int64]
    game_id: NDArray[np.str_]
    shooter: NDArray[np.int64]
    shooter_id: NDArray[np.str_]
    shooter_name: NDArray[np.str_]
    season: NDArray[np.str_]
    period_end: NDArray[np.bool_]

    def __post_init__(self) -> None:
        lengths = {f.name: len(getattr(self, f.name)) for f in fields(self)}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"ShotArrays fields differ in length: {lengths}")

    def __len__(self) -> int:
        return len(self.x_ft)

    @property
    def distance_ft(self) -> NDArray[np.float64]:
        return _distance_ft(self.x_ft, self.y_ft)

    def select(self, mask: NDArray[np.bool_]) -> ShotArrays:
        """Rows where ``mask`` is True. Codes and IDs carry over unchanged, so codes may skip
        values in the result."""
        return ShotArrays(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})
