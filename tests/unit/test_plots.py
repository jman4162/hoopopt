import matplotlib

matplotlib.use("Agg")

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from hoopopt import RadialZone, nba_2025_26
from hoopopt.data.synthetic import synthetic_shots
from hoopopt.reporting.plots import (
    PALETTE,
    court_figure,
    data_cliff_figure,
    shooter_concentration_figure,
)
from hoopopt.shots.binned import fit_bins
from hoopopt.shots.selection import shooter_concentration

S = synthetic_shots(seed=8, skill_sd=0.4, deep_selection=3.0)


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _cliff() -> Figure:
    pe = S.period_end
    return data_cliff_figure(
        fit_bins(S.distance_ft[~pe], S.made[~pe]),
        fit_bins(S.distance_ft[pe], S.made[pe]),
        support_limit_ft=34.0,
    )


def test_data_cliff() -> None:
    fig = _cliff()
    a, b = fig.axes[:2]
    assert a.get_yscale() == "log" and "attempts" in a.get_ylabel().lower()
    assert "make" in b.get_ylabel().lower()
    assert any("below minimum support" in t.get_text() for t in a.texts + b.texts)


def test_data_cliff_never_draws_infinite_or_zero_rates() -> None:
    fig = _cliff()
    for ax in fig.axes[:2]:
        for line in ax.get_lines():
            xs = np.asarray(line.get_xdata(), dtype=float)
            assert not np.isinf(xs).any()
        assert all(np.isfinite(ax.get_xlim()))
    # Period-end bins with no attempts are NaN gaps, not zeros.
    rate_line = [ln for ln in fig.axes[1].get_lines() if ln.get_color() == PALETTE["vermillion"]]
    assert rate_line
    ys = np.asarray(rate_line[0].get_ydata(), dtype=float)
    assert np.isnan(ys).any() and not (ys == 0).any()


def test_court_draws_each_arc() -> None:
    r = nba_2025_26().with_zones(RadialZone(4, 32.0))
    fig = court_figure(S.x_ft, S.y_ft, r, extra_arcs_ft=(36.0, 40.0), support_limit_ft=34.0)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert any(s == "4 pt \u00b7 32 ft" for s in labels)
    assert "36 ft" in labels and "40 ft" in labels
    assert sum("ft" in s for s in labels) >= 3
    assert fig.axes[0].get_aspect() == 1.0


def test_concentration_bars() -> None:
    deep = S.distance_ft > 30
    t = shooter_concentration(S.shooter_name[deep], S.made[deep])
    fig = shooter_concentration_figure(t, band_label="30+ ft", top_n=10)
    assert len(fig.axes[0].patches) == 10 and "top 10" in fig.axes[0].get_title().lower()
    assert "30+ ft attempts" in fig.axes[0].get_title()
