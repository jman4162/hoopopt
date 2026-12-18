"""Seeded synthetic shots with a known make probability (numpy only, no polars)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hoopopt.geometry import NBA_COURT, in_bounds
from hoopopt.rulesets.nba import nba_2025_26
from hoopopt.types import ShotArrays

_RIM_TO_BASELINE_FT = -NBA_COURT.baseline_y_ft


def true_make_probability(
    distance_ft: ArrayLike,
    *,
    intercept: float = 1.4,
    slope_per_ft: float = -0.08,
) -> NDArray[np.float64]:
    """Logistic make probability as a function of distance."""
    d = np.asarray(distance_ft, dtype=np.float64)
    return np.asarray(1.0 / (1.0 + np.exp(-(intercept + slope_per_ft * d))), dtype=np.float64)


def _sample_distances(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
    comp = rng.choice(4, size=n, p=[0.30, 0.20, 0.45, 0.05])
    d = np.empty(n, dtype=np.float64)
    n0, n1, n2, n3 = (int((comp == k).sum()) for k in range(4))
    d[comp == 0] = 1.0 + np.abs(rng.normal(0.0, 2.0, n0))
    d[comp == 1] = rng.uniform(4.0, 22.0, n1)
    d[comp == 2] = 23.75 + rng.exponential(1.5, n2)
    d[comp == 3] = rng.uniform(28.0, 45.0, n3)
    return d


def _sample_positions(
    rng: np.random.Generator, d: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Uniform angle among on-court angles at each distance (rejection sampling)."""
    n = len(d)
    # y >= baseline caps |theta| at arccos(-c); the sideline limit is applied by rejection.
    limit = np.arccos(-np.minimum(1.0, _RIM_TO_BASELINE_FT / d))
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    todo = np.arange(n)
    while len(todo):
        theta = rng.uniform(-1.0, 1.0, len(todo)) * limit[todo]
        xs, ys = d[todo] * np.sin(theta), d[todo] * np.cos(theta)
        ok = in_bounds(NBA_COURT, xs, ys)
        x[todo[ok]], y[todo[ok]] = xs[ok], ys[ok]
        todo = todo[~ok]
    return x, y


def synthetic_shots(
    *,
    n_games: int = 200,
    shots_per_game: int = 170,
    n_shooters: int = 150,
    seed: int = 0,
    intercept: float = 1.4,
    slope_per_ft: float = -0.08,
    skill_sd: float = 0.0,
    deep_selection: float = 0.0,
    game_sd: float = 0.0,
    deep_ft: float = 28.0,
    period_end_share: float = 0.01,
) -> ShotArrays:
    """Generate shots whose make rate follows a known logistic curve in distance.

    ``skill_sd`` adds a per-shooter logit offset. ``deep_selection`` makes better
    shooters take more shots beyond ``deep_ft`` (weights softmax(deep_selection * skill)),
    which biases the raw deep make rate above the curve. ``game_sd`` adds a per-game
    logit offset. Shooter and game IDs have the form ``synthetic:shooter0007`` and
    ``synthetic:game00042`` so they can never collide with a real ``nba:`` ID.
    """
    rng = np.random.default_rng(seed)
    n = n_games * shots_per_game

    d = _sample_distances(rng, n)
    x, y = _sample_positions(rng, d)

    skill: NDArray[np.float64] = np.zeros(n_shooters)
    if skill_sd > 0:
        skill = rng.normal(0.0, skill_sd, n_shooters)
    shooter = rng.integers(0, n_shooters, n)
    deep = d > deep_ft
    w = np.exp(deep_selection * (skill - np.max(skill)))
    shooter[deep] = rng.choice(n_shooters, size=int(deep.sum()), p=w / w.sum())

    game = np.repeat(np.arange(n_games, dtype=np.int64), shots_per_game)
    game_effect: NDArray[np.float64] = np.zeros(n_games)
    if game_sd > 0:
        game_effect = rng.normal(0.0, game_sd, n_games)

    logit = intercept + slope_per_ft * d + skill[shooter] + game_effect[game]
    made = rng.random(n) < 1.0 / (1.0 + np.exp(-logit))
    period_end = rng.random(n) < period_end_share

    names = np.array([f"S{i:03d}" for i in range(n_shooters)], dtype=np.str_)
    shooter_ids = np.array([f"synthetic:shooter{i:04d}" for i in range(n_shooters)], dtype=np.str_)
    game_ids = np.array([f"synthetic:game{i:05d}" for i in range(n_games)], dtype=np.str_)
    return ShotArrays(
        x_ft=x,
        y_ft=y,
        made=made,
        is_three=nba_2025_26().points_for(x, y) == 3,
        game=game,
        game_id=game_ids[game],
        shooter=shooter.astype(np.int64),
        shooter_id=shooter_ids[shooter],
        shooter_name=names[shooter],
        season=np.full(n, "synthetic"),
        period_end=period_end,
    )
