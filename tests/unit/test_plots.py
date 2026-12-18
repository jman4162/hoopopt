import matplotlib

matplotlib.use("Agg")

import io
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
from hoopopt.shots.selection import latest_season_labels, shooter_concentration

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
    assert any("normal play below minimum support" in t.get_text() for t in a.texts + b.texts)


def test_data_cliff_legend_uses_period_end_cutoff() -> None:
    labels = [t.get_text() for t in _cliff().axes[0].get_legend().get_texts()]
    assert labels == ["Normal play", "Period-end (≤3 s left)"]
    pe = S.period_end
    fig = data_cliff_figure(
        fit_bins(S.distance_ft[~pe], S.made[~pe]),
        fit_bins(S.distance_ft[pe], S.made[pe]),
        period_end_s=5,
    )
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels[1] == "Period-end (≤5 s left)"


def test_data_cliff_rejects_mismatched_bin_edges() -> None:
    pe = S.period_end
    normal = fit_bins(S.distance_ft[~pe], S.made[~pe])
    with pytest.raises(ValueError, match="bin edges"):
        data_cliff_figure(normal, fit_bins(S.distance_ft[pe], S.made[pe], max_ft=40.0))
    with pytest.raises(ValueError, match="bin edges"):
        data_cliff_figure(normal, fit_bins(S.distance_ft[pe], S.made[pe], bin_width_ft=2.0))


def test_data_cliff_draws_nothing_at_empty_bins() -> None:
    pe = S.period_end
    normal = fit_bins(S.distance_ft[~pe], S.made[~pe])
    period = fit_bins(S.distance_ft[pe], S.made[pe], min_support=5)
    assert (period.attempts[:-1] == 0).any() and (~period.supported & (period.attempts > 0)).any()
    fig = data_cliff_figure(normal, period, support_limit_ft=34.0)
    bottom = fig.axes[1]
    centers = (normal.lower_ft[:-1] + normal.upper_ft[:-1]) / 2
    for table, color in ((normal, PALETTE["blue"]), (period, PALETTE["vermillion"])):
        empty = table.attempts[:-1] == 0
        sup = table.supported[:-1] & ~empty
        lines = [
            ln
            for ln in bottom.get_lines()
            if ln.get_color() == color or ln.get_markeredgecolor() == color
        ]
        assert len(lines) == 2
        for ln in lines:
            xs = np.asarray(ln.get_xdata(), dtype=float)
            ys = np.asarray(ln.get_ydata(), dtype=float)
            assert not np.isinf(xs).any()
            np.testing.assert_allclose(xs, centers)
            assert np.isnan(ys[empty]).all()
        solid = next(ln for ln in lines if ln.get_linestyle() != "None")
        ys = np.asarray(solid.get_ydata(), dtype=float)
        assert np.array_equal(np.isfinite(ys), sup)
        hollow = next(ln for ln in lines if ln.get_linestyle() == "None")
        hy = np.asarray(hollow.get_ydata(), dtype=float)
        assert np.array_equal(
            np.isfinite(hy), ~sup & ~empty & np.isfinite(table.smoothed_rate[:-1])
        )


def test_court_center_circle_reaches_both_sides_of_midcourt() -> None:
    fig = court_figure(S.x_ft, S.y_ft, nba_2025_26())
    mid = nba_2025_26().court.midcourt_y_ft
    ys = np.concatenate([np.asarray(ln.get_ydata(), dtype=float) for ln in fig.axes[0].get_lines()])
    assert (ys < mid).any()
    circle = [
        np.asarray(ln.get_ydata(), dtype=float)
        for ln in fig.axes[0].get_lines()
        if len(ln.get_ydata()) == 120
    ][0]
    assert circle.min() < mid < circle.max()


def test_court_draws_each_arc() -> None:
    r = nba_2025_26().with_zones(RadialZone(4, 32.0))
    fig = court_figure(S.x_ft, S.y_ft, r, extra_arcs_ft=(36.0, 40.0), support_limit_ft=34.0)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert any(s == "4 pt \u00b7 32 ft" for s in labels)
    assert "36 ft" in labels and "40 ft" in labels
    assert sum("ft" in s for s in labels) >= 3
    assert fig.axes[0].get_aspect() == 1.0


@pytest.mark.parametrize(
    "x,y",
    [
        ([], []),  # no shots at all
        ([0.0, 1.0], [5.0, 3.0]),  # every shot inside min_distance_ft
        ([0.0], [60.0]),  # every long shot above y_max_ft
    ],
)
def test_court_with_no_kept_shots_draws_court_and_arcs(x: list[float], y: list[float]) -> None:
    r = nba_2025_26().with_zones(RadialZone(4, 32.0))
    fig = court_figure(np.array(x), np.array(y), r, extra_arcs_ft=(36.0,), support_limit_ft=34.0)
    assert len(fig.axes) == 1  # no colorbar
    ax = fig.axes[0]
    assert not ax.collections  # no hexbin
    labels = [t.get_text() for t in ax.texts]
    assert "4 pt \u00b7 32 ft" in labels and "36 ft" in labels
    assert len(ax.get_lines()) >= 5  # court outline, lane, 3 pt line, two arcs
    fig.savefig(io.BytesIO(), format="png")


def test_concentration_bars() -> None:
    deep = S.distance_ft > 30
    labels = latest_season_labels(S.shooter_id, S.shooter_name, S.season)
    t = shooter_concentration(S.shooter_id[deep], S.made[deep], labels=labels)
    fig = shooter_concentration_figure(t, band_label="30+ ft", top_n=10)
    assert len(fig.axes[0].patches) == 10 and "top 10" in fig.axes[0].get_title().lower()
    ticks = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert sorted(ticks) == sorted(t.names[:10]) and all(s.startswith("S") for s in ticks)
    assert "30+ ft attempts" in fig.axes[0].get_title()
