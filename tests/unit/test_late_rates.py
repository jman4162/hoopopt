import dataclasses
from typing import Any

import numpy as np
import pytest
from scipy.special import expit, logit

from hoopopt.simulation.rates import (
    ClosePossessions,
    Counted,
    LateRates,
    LateSample,
    LateThrees,
    estimate_rates,
    log_odds_move,
    moved_rate,
)

SHARES = ("p2", "p2_end", "s2", "ft", "r2", "r3", "r_ft")
THREES = ("p3", "p3_must", "p3_end")


def _counted(value: Any, game: Any = None) -> Counted:
    v = np.asarray(value, dtype=np.float64)
    codes = np.zeros(len(v)) if game is None else np.asarray(game)
    return Counted(value=v, game=codes.astype(np.int64))


def _threes(made: Any, game: Any = None) -> LateThrees:
    m = np.asarray(made, dtype=np.bool_)
    n = len(m)
    return LateThrees(
        made=m,
        game=(np.zeros(n) if game is None else np.asarray(game)).astype(np.int64),
        shooter_id=np.full(n, "nba:900101"),
        distance_ft=np.full(n, 25.0),
        corner=np.zeros(n, dtype=np.bool_),
    )


def _sample(n_games: int = 1, **parts: Any) -> LateSample:
    """One made and one missed trial per rate, 1 turnover in 50 s and a wait of 4 s, in game 0.

    ``parts`` replaces single rates by name, and ``turnovers``, ``seconds`` or ``foul_wait``.
    """
    trials = {name: parts.pop(name, _counted([1, 0])) for name in SHARES}
    threes = {name: parts.pop(name, _threes([1, 0])) for name in THREES}
    none = np.zeros(0, dtype=np.int64)
    sample = LateSample(
        game_ids=np.array([f"nba:00222009{i:02d}" for i in range(n_games)]),
        trials=trials,
        threes=threes,
        turnovers=_counted([1, 0]),
        seconds=_counted([20, 30]),
        foul_wait=_counted([4]),
        possessions=ClosePossessions(
            start_s=none,
            margin=none,
            won=none.astype(np.bool_),
            game=none,
            season=none.astype(np.str_),
        ),
        dropped={},
        dropped_out_of={},
        trips_by_foul_code={},
    )
    return dataclasses.replace(sample, **parts)


def test_rates_are_shares_of_trials() -> None:
    sample = _sample(
        p2=_counted([1, 0, 0, 1, 1]),
        p3=_threes([1, 0, 0]),
        p3_must=_threes([0, 0, 0, 1]),
        turnovers=_counted([1, 0, 2, 0]),
        seconds=_counted([20, 0, 24, 6]),
    )
    rates = estimate_rates(sample)
    assert rates == LateRates(
        p2=3 / 5, p3=1 / 3, p3_must=1 / 4, p2_end=0.5, p3_end=0.5,
        s2=0.5, ft=0.5, r2=0.5, r3=0.5, r_ft=0.5, h=3 / 50, k=4,
    )  # fmt: skip
    assert isinstance(rates.k, int) and isinstance(rates.p3, float)


def test_each_rate_reads_its_own_trials() -> None:
    shares = {name: i / 20 for i, name in enumerate((*SHARES, *THREES), start=1)}
    parts: dict[str, Any] = {n: _counted(np.arange(20) < 20 * shares[n]) for n in SHARES}
    parts |= {n: _threes(np.arange(20) < 20 * shares[n]) for n in THREES}
    rates = dataclasses.asdict(estimate_rates(_sample(**parts)))
    assert {name: rates[name] for name in shares} == pytest.approx(shares)


def test_k_rounds_halves_up() -> None:
    waits = _counted([3, 4, 9], game=[0, 1, 2])
    sample = _sample(3, foul_wait=_counted([3, 4]))
    assert estimate_rates(sample).k == 4  # median 3.5
    assert estimate_rates(_sample(foul_wait=_counted([4, 5]))).k == 5  # 4.5 is not rounded to 4
    sample = _sample(3, foul_wait=waits)
    assert estimate_rates(sample).k == 4
    # Counts repeat a game's waits or drop them: 3, 4 | 3, 3, 4 | 4, 9, 9 | 3, 9 (median 6).
    for weight, k in (([1, 1, 0], 4), ([2, 1, 0], 3), ([1, 0, 0], 3), ([1, 0, 1], 6)):
        assert estimate_rates(sample, weight).k == k, weight


def test_k_is_at_least_one_second() -> None:
    for waits in ([0], [0, 0, 0, 9], [0, 1], [1]):  # medians 0, 0, 0.5 and 1
        k = estimate_rates(_sample(foul_wait=_counted(waits))).k
        assert k == 1 and isinstance(k, int), waits
    sample = _sample(2, foul_wait=_counted([0, 5], game=[0, 1]))
    assert [estimate_rates(sample, w).k for w in ([2, 1], [1, 2])] == [1, 5]


def _random_sample(n_games: int, seed: int) -> LateSample:
    rng = np.random.default_rng(seed)

    def game(n: int) -> Any:
        return np.sort(rng.integers(0, n_games, n))

    parts: dict[str, Any] = {n: _counted(rng.random(60) < 0.4, game(60)) for n in SHARES}
    parts |= {n: _threes(rng.random(60) < 0.4, game(60)) for n in THREES}
    codes = game(80)
    return _sample(
        n_games,
        **parts,
        turnovers=_counted(rng.random(80) < 0.2, codes),
        seconds=_counted(rng.integers(0, 24, 80), codes),
        foul_wait=_counted(rng.integers(0, 15, 60), game(60)),
    )


def _repeated(sample: LateSample, counts: Any) -> LateSample:
    """The sample with every entry copied as often as its game is counted, and no weights."""

    def copy(part: Any) -> Any:
        rows = np.repeat(np.arange(len(part.game)), np.asarray(counts)[part.game])
        return type(part)(**{k: v[rows] for k, v in vars(part).items()})

    return dataclasses.replace(
        sample,
        trials={name: copy(part) for name, part in sample.trials.items()},
        threes={name: copy(part) for name, part in sample.threes.items()},
        turnovers=copy(sample.turnovers),
        seconds=copy(sample.seconds),
        foul_wait=copy(sample.foul_wait),
    )


def test_weighted_rates_equal_rates_of_repeated_games() -> None:
    sample = _random_sample(6, seed=20261218)
    counts = np.array([2, 0, 1, 0, 3, 0])
    weighted = dataclasses.asdict(estimate_rates(sample, counts))
    assert weighted == pytest.approx(dataclasses.asdict(estimate_rates(_repeated(sample, counts))))
    plain = dataclasses.asdict(estimate_rates(sample))
    assert all(weighted[name] != plain[name] for name in weighted if name != "k")
    assert estimate_rates(sample, np.ones(6)) == estimate_rates(sample)


@pytest.mark.parametrize("name", [*SHARES, *THREES, "h", "k"])
def test_a_rate_with_no_trials_is_an_error(name: str) -> None:
    field = {"h": "seconds", "k": "foul_wait"}.get(name, name)
    build: Any = _threes if name in THREES else _counted
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        estimate_rates(_sample(**{field: build([])}))
    # The only game with trials is not in the resample.
    sample = _sample(2, **{field: build([1, 1], game=[1, 1])})
    estimate_rates(sample, [1, 1])
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        estimate_rates(sample, [1, 0])


def test_possessions_of_no_length_give_no_turnover_rate() -> None:
    with pytest.raises(ValueError, match=r"\bh\b"):
        estimate_rates(_sample(turnovers=_counted([1]), seconds=_counted([0])))


@pytest.mark.parametrize("weight", [[1], [1, 1, 1], [1, -1], [1, 0.5], [1, np.nan], [1, np.inf]])
def test_game_weights_must_be_whole_counts(weight: list[float]) -> None:
    with pytest.raises(ValueError, match="weight"):
        estimate_rates(_sample(2), weight)


def test_log_odds_move_makes_expected_equal_actual() -> None:
    rng = np.random.default_rng(3)
    modeled = rng.uniform(0.2, 0.5, 3000)
    made = rng.random(3000) < 0.25
    c = log_odds_move(modeled, made)
    assert c < 0
    assert abs(np.sum(expit(logit(modeled) + c)) - np.sum(made)) < 1e-9
    # From odds of 1 to 4 to even odds.
    assert log_odds_move([0.2, 0.2, 0.2, 0.2], [1, 0, 1, 0]) == pytest.approx(np.log(4))


def test_log_odds_move_counts_each_shot_by_its_weight() -> None:
    rng = np.random.default_rng(4)
    modeled, made = rng.uniform(0.2, 0.5, 200), rng.random(200) < 0.4
    weight = rng.integers(0, 4, 200)
    rows = np.repeat(np.arange(200), weight)
    moved = log_odds_move(modeled, made, weight)
    assert moved == pytest.approx(log_odds_move(modeled[rows], made[rows]), abs=1e-12)
    assert moved != pytest.approx(log_odds_move(modeled, made), abs=1e-3)


def test_log_odds_move_rejects_all_makes_or_no_makes() -> None:
    p = [0.3, 0.4, 0.35]
    for made in ([1, 1, 1], [0, 0, 0]):
        with pytest.raises(ValueError, match="make"):
            log_odds_move(p, made)
    with pytest.raises(ValueError, match="make"):  # the only miss has weight 0
        log_odds_move(p, [1, 1, 0], [1, 2, 0])
    with pytest.raises(ValueError):
        log_odds_move([], [])
    with pytest.raises(ValueError):
        log_odds_move(p, [1, 0, 1], [0, 0, 0])


@pytest.mark.parametrize(
    ("modeled", "made", "weight"),
    [
        ([0.3, 1.0], [1, 0], None),
        ([0.0, 0.3], [1, 0], None),
        ([0.3, np.nan], [1, 0], None),
        ([0.3, 0.3], [1, 0.5], None),
        ([0.3, 0.3], [1, 0, 0], None),
        ([0.3, 0.3], [1, 0], [1]),
        ([0.3, 0.3], [1, 0], [1, -1]),
        ([0.3, 0.3], [1, 0], [1, np.nan]),
    ],
)
def test_log_odds_move_rejects_bad_input(modeled: Any, made: Any, weight: Any) -> None:
    with pytest.raises(ValueError):
        log_odds_move(modeled, made, weight)


def test_log_odds_move_beyond_ten_is_an_error() -> None:
    with pytest.raises(ValueError, match="10"):
        log_odds_move([1e-9, 1e-9], [1, 0])


def test_moved_rate() -> None:
    assert moved_rate(0.3, 0.0) == pytest.approx(0.3, abs=1e-15)
    assert moved_rate(0.5, np.log(3)) == pytest.approx(0.75)
    assert moved_rate(0.29, -0.4) == pytest.approx(1 / (1 + 0.71 / 0.29 * np.exp(0.4)))
    assert (moved_rate(0.0, 2.0), moved_rate(1.0, -2.0)) == (0.0, 1.0)
    assert isinstance(moved_rate(0.3, 0.1), float)
    for rate, move in ((-0.1, 0.0), (1.1, 0.0), (np.nan, 0.0), (0.3, np.nan), (0.3, np.inf)):
        with pytest.raises(ValueError):
            moved_rate(rate, move)
