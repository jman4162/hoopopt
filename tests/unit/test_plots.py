import matplotlib

matplotlib.use("Agg")

import io
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from itertools import combinations
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import StepPatch
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from numpy.typing import NDArray
from scipy.stats import binomtest

from hoopopt import RadialZone, nba_2025_26
from hoopopt.data.synthetic import synthetic_shots
from hoopopt.reporting.plots import (
    PALETTE,
    CurveBand,
    accuracy_margin_figure,
    comeback_gain_figure,
    court_figure,
    data_cliff_figure,
    line_value_figure,
    shooter_concentration_figure,
    solver_check_figure,
)
from hoopopt.shots.binned import BinTable, fit_bins
from hoopopt.shots.selection import latest_season_labels, shooter_concentration, top_share
from hoopopt.simulation.compare import CellTest, cell_test
from hoopopt.simulation.rates import ClosePossessions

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
    texts = [" ".join(t.get_text().split()) for t in a.texts + b.texts]
    assert "normal play below minimum support" in texts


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


def _box_ft(ax: Axes, text: Text) -> Bbox:
    """A drawn text's bounding box in data coordinates."""
    return text.get_window_extent().transformed(ax.transData.inverted())


def test_data_cliff_legend_shows_hollow_markers() -> None:
    fig = _cliff()
    legend = fig.axes[1].get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    want = "Normal play, below minimum support (<200 attempts)"
    assert want in labels
    assert all(lab.endswith("below minimum support (<200 attempts)") for lab in labels)
    handle = legend.legend_handles[labels.index(want)]
    assert isinstance(handle, Line2D)
    assert handle.get_markerfacecolor() == "white" and handle.get_linestyle() == "None"
    assert handle.get_markeredgecolor() == PALETTE["blue"]
    # Dashed lines run through the shaded region, so the legend needs an opaque box.
    assert legend.get_frame_on() and legend.get_frame().get_facecolor() == (1.0, 1.0, 1.0, 1.0)


def test_data_cliff_support_label_clears_every_dashed_line() -> None:
    fig = _cliff()
    fig.draw_without_rendering()
    top = fig.axes[0]
    label = next(t for t in top.texts if "minimum support" in t.get_text())
    box = _box_ft(top, label)
    for x in (23.75, 30.0, 32.0, 36.0, 40.0):
        assert not box.x0 <= x <= box.x1, x
    assert box.x0 > 34.0 and box.x1 < top.get_xlim()[1]


def test_data_cliff_attempt_steps_stop_at_the_last_regular_bin() -> None:
    fig = _cliff()
    top = fig.axes[0]
    steps = [p for p in top.patches if isinstance(p, StepPatch)]
    assert len(steps) == 2
    for step in steps:
        data = step.get_data()
        assert data.baseline is None  # no vertical drop at either end
        assert data.edges[-1] == 50.0 and np.isfinite(data.edges).all()
    assert top.get_xlim() == (22.0, 50.0)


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


def test_court_arc_labels_clear_the_center_circle_and_each_other() -> None:
    ruleset = nba_2025_26()
    fig = court_figure(
        S.x_ft, S.y_ft, ruleset, extra_arcs_ft=(30.0, 32.0, 36.0, 40.0), support_limit_ft=34.0
    )
    ax = fig.axes[0]
    fig.draw_without_rendering()
    names = {"30 ft", "32 ft", "36 ft", "40 ft"}
    boxes = {t.get_text(): _box_ft(ax, t) for t in ax.texts if t.get_text() in names}
    assert set(boxes) == names
    mid = ruleset.court.midcourt_y_ft
    for name, box in boxes.items():
        nearest_x = np.clip(0.0, box.x0, box.x1)
        nearest_y = np.clip(mid, box.y0, box.y1)
        assert np.hypot(nearest_x, nearest_y - mid) > 6.0, name  # outside the center circle
    for a, b in (("30 ft", "32 ft"), ("36 ft", "40 ft")):
        assert not boxes[a].overlaps(boxes[b])
        ca, cb = boxes[a].get_points().mean(axis=0), boxes[b].get_points().mean(axis=0)
        assert np.hypot(*(ca - cb)) > 8.0, (a, b)


def test_court_labels_the_three_point_line_inside_the_arc() -> None:
    fig = court_figure(S.x_ft, S.y_ft, nba_2025_26())
    ax = fig.axes[0]
    label = next(t for t in ax.texts if t.get_text() == "3-pt line \u00b7 23.75 ft")
    fig.draw_without_rendering()
    box = _box_ft(ax, label)
    half_width = max(abs(box.x0), abs(box.x1))
    assert half_width < 22.0
    assert box.y1 < np.sqrt(23.75**2 - half_width**2)  # the box's top corners stay inside


def test_concentration_bars() -> None:
    deep = S.distance_ft > 30
    labels = latest_season_labels(S.shooter_id, S.shooter_name, S.season)
    t = shooter_concentration(S.shooter_id[deep], S.made[deep], labels=labels)
    fig = shooter_concentration_figure(t, band_label="30+ ft", top_n=10)
    assert len(fig.axes[0].patches) == 10 and "top 10" in fig.axes[0].get_title().lower()
    ticks = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert sorted(ticks) == sorted(t.names[:10]) and all(s.startswith("S") for s in ticks)
    assert "30+ ft attempts" in fig.axes[0].get_title()
    assert f"take {top_share(t, 10):.1%} of" in fig.axes[0].get_title()  # one decimal


# The line-value and accuracy-margin figures.

RADII = np.round(np.arange(25.0, 33.0 + 1e-9, 0.05), 10)
E_REF = 1.08  # points; alpha 0.9 and four points then need a 24.3% make rate
NEED_90 = "needed to match 90% of a three"
NEED_100 = "needed to match a three"
RAW_LABEL = "shots players chose"


def _rate(at_25: float, at_33: float) -> NDArray[np.float64]:
    """Make probability at each radius, a straight line in log-odds between two values."""
    a, b = np.log(at_25 / (1 - at_25)), np.log(at_33 / (1 - at_33))
    return np.asarray(1 / (1 + np.exp(-(a + (b - a) * (RADII - 25) / 8))))


def _band(label: str, center: NDArray[np.float64], half: float) -> CurveBand:
    """A band around ``center`` that is ``half`` wide on each side at 25 ft and double at 33 ft."""
    width = half * (1 + (RADII - 25) / 8)
    return CurveBand(label, center, center - width, center + width)


FAR = _rate(0.39, 0.32)
CROSSING = _rate(0.33, 0.175)  # under 24.3% from 29.05 ft on


def _flat(rate: float) -> NDArray[np.float64]:
    return np.full(len(RADII), rate)


def _value_figure(
    rates: dict[str, NDArray[np.float64]],
    *,
    half: float = 0.012,
    placed_ft: float = 33.0,
    at_least: bool = True,
    alpha: float = 0.9,
) -> Figure:
    curves = [_band(name, 4 * rate, 4 * half) for name, rate in rates.items()]
    return line_value_figure(
        RADII, curves, e_ref=E_REF, alpha=alpha, placed_ft=placed_ft, at_least=at_least
    )


def _raw_bins(
    attempts: dict[int, int], rates: dict[int, float] | None = None, default: float = 0.36
) -> BinTable:
    """1 ft bins with the given attempts at each left edge and makes at about the given rates."""
    feet = np.concatenate([np.full(n, ft + 0.5) for ft, n in attempts.items()])
    made = np.concatenate(
        [np.arange(n) < round((rates or {}).get(ft, default) * n) for ft, n in attempts.items()]
    )
    return fit_bins(feet, made)


RAW = _raw_bins(
    {24: 900, 25: 800, 26: 700, 27: 500, 28: 300, 29: 200, 30: 120, 32: 45, 33: 20, 34: 9},
    {25: 0.375, 26: 0.37, 27: 0.36, 28: 0.35, 29: 0.365, 30: 0.33, 32: 0.36, 33: 0.25},
)

VALUE_CASES: dict[str, Callable[[], Figure]] = {
    "far-above": lambda: _value_figure({"median shooter": FAR}),
    "crossing": lambda: _value_figure(
        {"median shooter": CROSSING}, placed_ft=29.05, at_least=False
    ),
    "overlapping-bands": lambda: _value_figure(
        {"median shooter": FAR, "90th percentile shooter": _rate(0.405, 0.335)}, half=0.018
    ),
    "overlapping-bands-crossing": lambda: _value_figure(
        {"median shooter": CROSSING, "90th percentile shooter": _rate(0.345, 0.187)},
        half=0.015,
        placed_ft=29.05,
        at_least=False,
    ),
    "target-equals-a-three": lambda: _value_figure({"median shooter": FAR}, alpha=1.0),
    "target-near-a-three": lambda: _value_figure({"median shooter": FAR}, alpha=0.98),
    "placed-at-25": lambda: _value_figure(
        {"median shooter": _rate(0.24, 0.15)}, placed_ft=25.0, at_least=False
    ),
    "just-above-the-target": lambda: _value_figure({"median shooter": _rate(0.36, 0.25)}),
}
MARGIN_CASES: dict[str, Callable[[], Figure]] = {
    "far-above": lambda: accuracy_margin_figure(
        RADII, _band("median shooter", FAR, 0.012), required={NEED_90: _flat(0.243)}, raw=RAW
    ),
    "close-required-lines": lambda: accuracy_margin_figure(
        RADII,
        _band("median shooter", FAR, 0.012),
        required={NEED_90: _flat(0.243), NEED_100: _flat(0.27)},
        raw=RAW,
    ),
    "crossing": lambda: accuracy_margin_figure(
        RADII,
        _band("median shooter", CROSSING, 0.012),
        required={NEED_90: _flat(0.243), NEED_100: _flat(0.27)},
        raw=RAW,
    ),
    "no-raw": lambda: accuracy_margin_figure(
        RADII,
        _band("median shooter", FAR, 0.02),
        required={NEED_90: _flat(0.243), NEED_100: _flat(0.27)},
    ),
    "wild-raw-rates": lambda: accuracy_margin_figure(
        RADII,
        _band("median shooter", FAR, 0.012),
        required={NEED_90: _flat(0.243), NEED_100: _flat(0.27)},
        raw=_raw_bins({25: 400, 28: 90, 31: 2, 32: 1, 33: 3}, {31: 1.0, 32: 0.0, 33: 0.67}),
    ),
}
ALL_CASES = [
    *(pytest.param(f, id=f"value-{k}") for k, f in VALUE_CASES.items()),
    *(pytest.param(f, id=f"margin-{k}") for k, f in MARGIN_CASES.items()),
]


def _plot_texts(ax: Axes) -> list[Text]:
    legend = ax.get_legend()
    return [*ax.texts, *(legend.get_texts() if legend is not None else [])]


def _all_texts(fig: Figure) -> list[Text]:
    """Every text a reader sees: labels in the plot, axis labels, and tick labels in range."""
    ax = fig.axes[0]
    texts = [*_plot_texts(ax), ax.xaxis.label, ax.yaxis.label]
    for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        texts += [t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi]
    return [t for t in texts if t.get_text()]


def _text(fig: Figure, wanted: str) -> Text:
    """The one text in the plot that contains ``wanted``, with line breaks read as spaces."""
    found = [t for t in _plot_texts(fig.axes[0]) if wanted in " ".join(t.get_text().split())]
    assert len(found) == 1, (wanted, [t.get_text() for t in found])
    return found[0]


def _level_line(fig: Figure, y: float) -> Line2D:
    """The one horizontal line drawn at ``y``."""
    found = []
    for ln in fig.axes[0].get_lines():
        ys = np.asarray(ln.get_ydata(), dtype=float)
        if len(ys) > 1 and np.allclose(ys, y, atol=1e-9):
            found.append(ln)
    assert len(found) == 1, y
    return found[0]


def _markers(fig: Figure) -> list[Line2D]:
    return [ln for ln in fig.axes[0].get_lines() if ln.get_marker() not in ("None", "", None)]


def _shading(fig: Figure) -> list[PolyCollection]:
    return [c for c in fig.axes[0].collections if isinstance(c, PolyCollection)]


def _check_texts_are_apart_and_inside(fig: Figure) -> None:
    fig.draw_without_rendering()
    texts = _all_texts(fig)
    boxes = [t.get_window_extent() for t in texts]
    for t, box in zip(texts, boxes, strict=True):
        assert fig.bbox.x0 <= box.x0 and box.x1 <= fig.bbox.x1, t.get_text()
        assert fig.bbox.y0 <= box.y0 and box.y1 <= fig.bbox.y1, t.get_text()
    for i, a in enumerate(boxes):
        for j in range(i):
            assert not a.overlaps(boxes[j]), (texts[i].get_text(), texts[j].get_text())
    frame = fig.axes[0].bbox
    labels = _plot_texts(fig.axes[0])
    assert len(labels) >= 2
    for t in labels:
        box = t.get_window_extent()
        assert frame.x0 <= box.x0 and box.x1 <= frame.x1, t.get_text()
        assert frame.y0 <= box.y0 and box.y1 <= frame.y1, t.get_text()


def _check_no_line_or_marker_runs_through_a_label(fig: Figure) -> None:
    fig.draw_without_rendering()
    texts = _plot_texts(fig.axes[0])
    assert texts
    for t in texts:
        box = t.get_window_extent()
        for ln in fig.axes[0].get_lines():
            path = ln.get_path().transformed(ln.get_transform())
            if ln.get_linestyle() != "None" and len(path.vertices) > 1:
                assert not path.intersects_bbox(box, filled=False), t.get_text()
            if ln.get_marker() not in ("None", "", None):
                reach = ln.get_markersize() / 2 * fig.dpi / 72
                for x, y in np.asarray(path.vertices):
                    around = Bbox.from_extents(x - reach, y - reach, x + reach, y + reach)
                    assert not box.overlaps(around), t.get_text()


@pytest.mark.parametrize("make", ALL_CASES)
def test_no_text_overlaps_text_or_leaves_its_frame(make: Callable[[], Figure]) -> None:
    _check_texts_are_apart_and_inside(make())


@pytest.mark.parametrize("make", ALL_CASES)
def test_no_line_or_marker_runs_through_a_label(make: Callable[[], Figure]) -> None:
    _check_no_line_or_marker_runs_through_a_label(make())


def _gap_pt(fig: Figure, text: Text, line: Line2D) -> float:
    """Shortest vertical distance in points from a label's box to a line passing over or under."""
    box = text.get_window_extent()
    x, y = np.asarray(line.get_path().transformed(line.get_transform()).vertices).T
    ys = np.interp(np.linspace(box.x0, box.x1, 50), x, y)
    return float(np.maximum(box.y0 - ys, ys - box.y1).clip(min=0.0).min()) * 72 / fig.dpi


@pytest.mark.parametrize(
    "make,levels",
    [
        (VALUE_CASES["far-above"], {"a three": E_REF, "target": 0.9 * E_REF}),
        (VALUE_CASES["crossing"], {"a three": E_REF, "target": 0.9 * E_REF}),
        (VALUE_CASES["target-near-a-three"], {"a three": E_REF, "target": 0.98 * E_REF}),
        (MARGIN_CASES["close-required-lines"], {NEED_90: 24.3, NEED_100: 27.0}),
        (MARGIN_CASES["crossing"], {NEED_90: 24.3, NEED_100: 27.0}),
        (MARGIN_CASES["wild-raw-rates"], {NEED_90: 24.3, NEED_100: 27.0}),
    ],
    ids=["far", "crossing", "near", "margin-close", "margin-crossing", "margin-wild"],
)
def test_level_line_labels_sit_by_their_own_line(
    make: Callable[[], Figure], levels: dict[str, float]
) -> None:
    fig = make()
    fig.draw_without_rendering()
    assert fig.axes[0].get_legend() is None
    lines = {name: _level_line(fig, y) for name, y in levels.items()}
    for name, own in lines.items():
        text = next(t for t in fig.axes[0].texts if t.get_text().startswith(name))
        assert text.get_color() == own.get_color()
        gap = _gap_pt(fig, text, own)
        assert gap < 12.0, name
        assert all(gap < _gap_pt(fig, text, ln) for ln in lines.values() if ln is not own), name


@pytest.mark.parametrize("case", ["overlapping-bands", "overlapping-bands-crossing"])
def test_overlapping_shooters_keep_their_own_labels(case: str) -> None:
    fig = VALUE_CASES[case]()
    fig.draw_without_rendering()
    names = ["median shooter", "90th percentile shooter"]
    texts = [_text(fig, name) for name in names]
    assert len({t.get_color() for t in texts}) == 2
    curves = [
        next(ln for ln in fig.axes[0].get_lines() if ln.get_color() == t.get_color()) for t in texts
    ]
    for text, own, other in zip(texts, curves, curves[::-1], strict=True):
        assert _gap_pt(fig, text, own) < _gap_pt(fig, text, other)
    # The higher curve is named above the bands and the lower one below them.
    assert texts[1].get_window_extent().y0 > texts[0].get_window_extent().y1


@pytest.mark.parametrize("case", list(VALUE_CASES))
def test_labels_stay_off_the_bands_where_there_is_room(case: str) -> None:
    fig = VALUE_CASES[case]()
    fig.draw_without_rendering()
    ax = fig.axes[0]
    assert len(ax.texts) >= 4 and _shading(fig)
    for t in ax.texts:
        for band in _shading(fig):
            outline = band.get_paths()[0].transformed(ax.transData)
            assert not outline.intersects_bbox(t.get_window_extent(), filled=True), t.get_text()


def test_curve_label_keeps_its_distance_from_the_reference_lines() -> None:
    # The spot nearest the middle of this curve is 5 points above the "a three" line.
    fig = _value_figure({"median shooter": _rate(0.30, 0.19)}, placed_ft=28.85, at_least=False)
    fig.draw_without_rendering()
    text = _text(fig, "median shooter")
    for y in (E_REF, 0.9 * E_REF):
        assert _gap_pt(fig, text, _level_line(fig, y)) > 8.0


def test_legend_names_only_the_lines_without_room_for_a_label() -> None:
    required = {f"needed, version {i}": _flat(0.243 + 0.002 * i) for i in range(3)}
    fig = accuracy_margin_figure(RADII, _band("median shooter", FAR, 0.012), required=required)
    legend = fig.axes[0].get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["needed, version 1"]  # the middle line
    (handle,) = legend.legend_handles
    assert isinstance(handle, Line2D)
    middle = _level_line(fig, 24.5)
    assert (handle.get_color(), handle.get_linestyle()) == (
        middle.get_color(),
        middle.get_linestyle(),
    )
    direct = {t.get_text() for t in fig.axes[0].texts}
    assert direct == {"median shooter", "needed, version 0", "needed, version 2"}
    _check_texts_are_apart_and_inside(fig)
    _check_no_line_or_marker_runs_through_a_label(fig)


def test_labels_stay_out_of_the_legend() -> None:
    fig = line_value_figure(
        RADII,
        [
            _band("median shooter", 4 * _rate(0.295, 0.163), 0.02),
            _band("90th percentile shooter", 4 * _rate(0.341, 0.21), 0.02),
            _band("average shooter", 4 * _rate(0.383, 0.251), 0.02),
        ],
        e_ref=1.15,
        alpha=0.8,
        placed_ft=31.95,
        at_least=False,
    )
    assert fig.axes[0].get_legend() is not None
    _check_texts_are_apart_and_inside(fig)
    _check_no_line_or_marker_runs_through_a_label(fig)


@pytest.mark.parametrize("make", ALL_CASES)
def test_figure_text_has_no_code_names(make: Callable[[], Figure]) -> None:
    words = " ".join(t.get_text() for t in _all_texts(make())).lower()
    assert "median shooter" in words
    assert "alpha" not in words and "e_ref" not in words and "_" not in words
    assert not any("\u0370" <= c <= "\u03ff" for c in words)  # Greek


def test_axis_labels_name_their_units() -> None:
    value, margin = VALUE_CASES["far-above"]().axes[0], MARGIN_CASES["far-above"]().axes[0]
    for ax in (value, margin):
        assert "(ft)" in ax.get_xlabel() and "line" in ax.get_xlabel()
    assert "points" in value.get_ylabel().lower() and "attempt" in value.get_ylabel().lower()
    assert "%" in margin.get_ylabel() and "make rate" in margin.get_ylabel().lower()


@pytest.mark.parametrize("make", ALL_CASES)
def test_the_lowest_and_highest_y_values_are_labeled(make: Callable[[], Figure]) -> None:
    ax = make().axes[0]
    ticks, (lo, hi) = ax.get_yticks(), ax.get_ylim()
    assert ticks[0] == pytest.approx(lo) and ticks[-1] == pytest.approx(hi)
    assert lo >= 0.0 and len(ticks) >= 4
    assert ax.get_lines()
    for ln in ax.get_lines():
        ys = np.asarray(ln.get_ydata(), dtype=float)
        assert lo <= ys.min() and ys.max() <= hi


def test_margin_axis_stays_between_0_and_100_percent() -> None:
    raw = _raw_bins({25: 400, 31: 2, 32: 1}, {31: 1.0, 32: 0.0})
    fig = accuracy_margin_figure(
        RADII, _band("median shooter", FAR, 0.012), required={NEED_90: _flat(0.243)}, raw=raw
    )
    assert fig.axes[0].get_ylim() == (0.0, 100.0)
    (hollow,) = _markers(fig)
    assert not hollow.get_clip_on()  # markers at 0% and 100% show in full
    fig.draw_without_rendering()
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels[0] == "0%" and labels[-1] == "100%"


def test_value_figure_draws_each_curve_and_both_reference_lines() -> None:
    fig = VALUE_CASES["overlapping-bands"]()
    lines = fig.axes[0].get_lines()
    for rate in (FAR, _rate(0.405, 0.335)):
        assert any(
            len(ln.get_ydata()) == len(RADII) and np.allclose(np.asarray(ln.get_ydata()), 4 * rate)
            for ln in lines
        )
    three, target = _level_line(fig, E_REF), _level_line(fig, 0.9 * E_REF)
    assert three.get_linestyle() != target.get_linestyle()
    x0, x1 = fig.axes[0].get_xlim()
    assert x0 <= 25.0 and x1 >= 33.0 and x1 - x0 < 9.0


def test_bands_cover_low_to_high() -> None:
    fig = VALUE_CASES["overlapping-bands"]()
    bands = _shading(fig)
    assert len(bands) == 2
    for band, rate in zip(bands, (FAR, _rate(0.405, 0.335)), strict=True):
        y = band.get_paths()[0].vertices[:, 1]
        assert y.max() == pytest.approx(4 * (rate[0] + 0.018))
        assert y.min() == pytest.approx(4 * (rate[-1] - 0.036))


@pytest.mark.parametrize("alpha,share", [(0.9, "90%"), (0.8, "80%"), (1.0, "100%")])
def test_target_label_says_what_share_of_a_three_it_is(alpha: float, share: str) -> None:
    fig = _value_figure({"median shooter": FAR}, alpha=alpha)
    assert _text(fig, "target").get_text() == f"target: {share} of a three"


def test_at_least_appears_only_for_a_line_that_could_be_farther() -> None:
    fig = VALUE_CASES["far-above"]()
    assert "at least 33 ft" in " ".join(_text(fig, "33 ft").get_text().split())
    same_place = _value_figure({"median shooter": FAR}, placed_ft=33.0, at_least=False)
    assert "33 ft" in _text(same_place, "33 ft").get_text()
    for other in (same_place, VALUE_CASES["crossing"]()):
        assert not any("at least" in t.get_text() for t in other.axes[0].texts)
    assert "29.05 ft" in _text(VALUE_CASES["crossing"](), "29.05 ft").get_text()


def test_at_least_names_the_placed_distance() -> None:
    curve = _band("median shooter", 4 * FAR, 0.05)
    fig = line_value_figure(RADII + 1.0, [curve], e_ref=E_REF, placed_ft=34.0, at_least=True)
    assert "at least 34 ft" in " ".join(_text(fig, "34 ft").get_text().split())


def test_a_line_at_the_closest_radius_reads_or_closer() -> None:
    closest = VALUE_CASES["placed-at-25"]()
    assert _text(closest, "four-point line").get_text() == "four-point line: 25 ft or closer"
    curve = _band("median shooter", 4 * _rate(0.24, 0.15), 0.05)
    for radii, placed_ft, at_least, want in (
        (RADII + 1.0, 26.0, False, "four-point line: 26 ft or closer"),
        (RADII, 25.05, False, "four-point line: 25.05 ft"),
        (RADII, 25.0, True, "four-point line: at least 25 ft"),
    ):
        fig = line_value_figure(radii, [curve], e_ref=E_REF, placed_ft=placed_ft, at_least=at_least)
        assert _text(fig, "four-point line").get_text() == want


def test_placed_marker_sits_on_the_first_curve() -> None:
    for case, rate, x in (("overlapping-bands", FAR, 33.0), ("crossing", CROSSING, 29.05)):
        (marker,) = _markers(VALUE_CASES[case]())
        assert list(np.asarray(marker.get_xdata())) == [x]
        want = 4 * rate[np.flatnonzero(x == RADII)[0]]
        assert np.asarray(marker.get_ydata())[0] == pytest.approx(want)


def test_placed_distance_is_written_beside_a_vertical_line_there() -> None:
    for case, x in (("far-above", 33.0), ("crossing", 29.05), ("placed-at-25", 25.0)):
        fig = VALUE_CASES[case]()
        fig.draw_without_rendering()
        ax = fig.axes[0]
        uprights = [ln for ln in ax.get_lines() if list(np.asarray(ln.get_xdata())) == [x, x]]
        assert len(uprights) == 1
        box = _text(fig, "four-point line").get_window_extent()
        at = ax.transData.transform((x, 1.0))[0]
        assert min(abs(box.x0 - at), abs(box.x1 - at)) * 72 / fig.dpi < 6.0, case


def test_margin_figure_draws_probabilities_as_percent() -> None:
    fig = MARGIN_CASES["close-required-lines"]()
    modeled = [
        ln
        for ln in fig.axes[0].get_lines()
        if len(ln.get_ydata()) == len(RADII) and np.allclose(np.asarray(ln.get_ydata()), 100 * FAR)
    ]
    assert len(modeled) == 1
    assert _level_line(fig, 24.3) is not _level_line(fig, 27.0)
    fig.draw_without_rendering()
    assert all(t.get_text().endswith("%") for t in fig.axes[0].get_yticklabels())


def _gap_shading(fig: Figure) -> PolyCollection:
    """The shading that is not the modeled curve's band, which has the curve's color."""
    blue = to_rgba(PALETTE["blue"])[:3]
    (gap,) = [c for c in _shading(fig) if tuple(c.get_facecolor()[0][:3]) != blue]
    return gap


def test_gap_is_shaded_from_the_first_required_line_up_to_the_model() -> None:
    model = _band("median shooter", CROSSING, 0.012)
    near, far = _flat(0.243), _flat(0.30)
    for required, level, crossing_ft in (
        ({"a": near, "b": far}, 24.3, 29.05),
        ({"b": far, "a": near}, 30.0, 26.4),
    ):
        gap = _gap_shading(accuracy_margin_figure(RADII, model, required=required))
        outline = np.vstack([p.vertices for p in gap.get_paths()])
        assert outline[:, 0].min() == 25.0
        assert outline[:, 0].max() == pytest.approx(crossing_ft, abs=0.1)
        assert outline[:, 1].min() == pytest.approx(level, abs=0.05)
        assert outline[:, 1].max() == pytest.approx(33.0)


def test_gap_is_shaded_on_both_sides_of_a_dip() -> None:
    dip = 0.30 - 0.10 * np.exp(-((RADII - 29.0) ** 2))
    fig = accuracy_margin_figure(
        RADII, _band("median shooter", dip, 0.01), required={NEED_90: _flat(0.243)}
    )
    paths = [p.vertices for p in _gap_shading(fig).get_paths()]
    assert len(paths) == 2
    assert all(p[:, 1].min() >= 24.3 - 1e-9 for p in paths)


def test_nothing_is_shaded_when_the_model_is_below_the_required_rate() -> None:
    fig = accuracy_margin_figure(
        RADII,
        _band("median shooter", _rate(0.22, 0.15), 0.01),
        required={NEED_90: _flat(0.243)},
    )
    blue = to_rgba(PALETTE["blue"])[:3]
    assert any(tuple(c.get_facecolor()[0][:3]) == blue for c in _shading(fig))  # the band
    gaps = [c for c in _shading(fig) if tuple(c.get_facecolor()[0][:3]) != blue]
    assert not any(len(p.vertices) for c in gaps for p in c.get_paths())


def test_raw_bins_are_hollow_markers_at_left_edges_with_attempts() -> None:
    (hollow,) = _markers(MARGIN_CASES["far-above"]())
    # 24 and 34 ft are outside 25 to 33 ft, and nobody shot from 31 ft.
    assert list(np.asarray(hollow.get_xdata())) == [25, 26, 27, 28, 29, 30, 32, 33]
    np.testing.assert_allclose(
        np.asarray(hollow.get_ydata()), 100 * RAW.raw_rate[[*range(25, 31), 32, 33]]
    )
    assert hollow.get_markerfacecolor() == "white" and hollow.get_linestyle() == "None"
    assert _text(MARGIN_CASES["far-above"](), RAW_LABEL).get_text() == RAW_LABEL


def test_open_ended_bin_is_never_drawn() -> None:
    radii = np.arange(48.0, 52.5, 0.5)
    curve = CurveBand("median shooter", *(np.full(len(radii), r) for r in (0.1, 0.08, 0.12)))
    raw = fit_bins(np.array([48.5] * 10 + [49.5] * 10 + [60.0] * 10), np.arange(30) % 5 == 0)
    fig = accuracy_margin_figure(
        radii, curve, required={NEED_90: np.full(len(radii), 0.05)}, raw=raw
    )
    (hollow,) = _markers(fig)
    assert list(np.asarray(hollow.get_xdata())) == [48, 49]


@pytest.mark.parametrize("raw", [None, _raw_bins({10: 50, 24: 50, 34: 50})])
def test_no_raw_label_without_raw_markers(raw: BinTable | None) -> None:
    fig = accuracy_margin_figure(
        RADII, _band("median shooter", FAR, 0.012), required={NEED_90: _flat(0.243)}, raw=raw
    )
    assert not _markers(fig)
    assert {t.get_text() for t in _plot_texts(fig.axes[0])} == {"median shooter", NEED_90}


def _with_nan(a: NDArray[np.float64]) -> NDArray[np.float64]:
    out = a.copy()
    out[3] = np.nan
    return out


def _bad_curves() -> list[Any]:
    ok = _band("median shooter", FAR, 0.012)
    return [
        pytest.param(CurveBand("x", ok.center[1:], ok.low, ok.high), "length", id="short-center"),
        pytest.param(CurveBand("x", ok.center, ok.low[1:], ok.high), "length", id="short-low"),
        pytest.param(CurveBand("x", ok.center, ok.low, ok.high[1:]), "length", id="short-high"),
        pytest.param(CurveBand("x", _with_nan(ok.center), ok.low, ok.high), "NaN", id="nan-center"),
        pytest.param(CurveBand("x", ok.center, _with_nan(ok.low), ok.high), "NaN", id="nan-low"),
        pytest.param(CurveBand("x", ok.center, ok.low, _with_nan(ok.high)), "NaN", id="nan-high"),
    ]


@pytest.mark.parametrize("bad,message", _bad_curves())
def test_bad_curves_raise(bad: CurveBand, message: str) -> None:
    good = _band("median shooter", FAR, 0.012)
    with pytest.raises(ValueError, match=message):
        line_value_figure(RADII, [good, bad], e_ref=E_REF, placed_ft=33.0, at_least=True)
    with pytest.raises(ValueError, match=message):
        accuracy_margin_figure(RADII, bad, required={NEED_90: _flat(0.243)})


@pytest.mark.parametrize("part", ["low", "high"])
def test_a_curve_outside_its_band_raises(part: str) -> None:
    good = _band("median shooter", FAR, 0.012)
    parts = {"low": good.low.copy(), "high": good.high.copy()}
    parts[part][3] = good.center[3]
    touching = CurveBand("median shooter", good.center, **parts)
    line_value_figure(RADII, [touching], e_ref=E_REF, placed_ft=33.0, at_least=True)
    parts[part][3] += 0.001 if part == "low" else -0.001
    crossed = CurveBand("median shooter", good.center, **parts)
    with pytest.raises(ValueError, match="low <= center <= high"):
        line_value_figure(RADII, [good, crossed], e_ref=E_REF, placed_ft=33.0, at_least=True)
    with pytest.raises(ValueError, match="low <= center <= high"):
        accuracy_margin_figure(RADII, crossed, required={NEED_90: _flat(0.243)})


@pytest.mark.parametrize("width_ft", [0.5, 2.0])
def test_raw_bins_that_are_not_1_ft_wide_raise(width_ft: float) -> None:
    raw = fit_bins(np.linspace(24.0, 34.0, 200), np.arange(200) % 3 == 0, bin_width_ft=width_ft)
    with pytest.raises(ValueError, match="1 ft wide"):
        accuracy_margin_figure(
            RADII, _band("median shooter", FAR, 0.012), required={NEED_90: _flat(0.243)}, raw=raw
        )


def test_empty_inputs_raise() -> None:
    good = _band("median shooter", FAR, 0.012)
    with pytest.raises(ValueError, match="curves"):
        line_value_figure(RADII, [], e_ref=E_REF, placed_ft=33.0, at_least=True)
    with pytest.raises(ValueError, match="required"):
        accuracy_margin_figure(RADII, good, required={})


@pytest.mark.parametrize("line,message", [(_flat(0.243)[1:], "length"), (_with_nan(FAR), "NaN")])
def test_bad_required_lines_raise(line: NDArray[np.float64], message: str) -> None:
    good = _band("median shooter", FAR, 0.012)
    with pytest.raises(ValueError, match=message):
        accuracy_margin_figure(RADII, good, required={NEED_90: _flat(0.243), NEED_100: line})


@pytest.mark.parametrize("placed_ft", [24.9, 33.1, float("inf"), float("nan")])
def test_placed_line_outside_the_radii_raises(placed_ft: float) -> None:
    good = _band("median shooter", FAR, 0.012)
    with pytest.raises(ValueError, match="placed_ft"):
        line_value_figure(RADII, [good], e_ref=E_REF, placed_ft=placed_ft, at_least=True)


# The solver against real games. Every number here is made up.

MARGINS = np.arange(-8, 9)
PANELS = ["1 to 24 s left", "25 to 60 s left", "61 to 120 s left"]


def _cells(
    n: Mapping[tuple[int, int], int] | None = None,
    won: Mapping[tuple[int, int], int] | None = None,
) -> CellTest:
    """51 cells with a different count, prediction and win share in each.

    ``n`` and ``won`` replace the possessions and the wins of single cells, keyed by position of
    the time bin (0 to 2) and margin.
    """
    margin = np.tile(MARGINS, 3)
    time_bin = np.repeat(np.arange(3), 17)
    count = 40 + 3 * np.arange(51)
    predicted = 1 / (1 + np.exp(-(margin + 0.6) / np.array([1.3, 2.2, 3.6])[time_bin]))
    wins = np.round(count * np.clip(predicted + 0.05 * np.cos(np.arange(51)), 0, 1))
    for (b, m), value in (n or {}).items():
        count[17 * b + m + 8] = value
        wins[17 * b + m + 8] = value // 2
    for (b, m), value in (won or {}).items():
        wins[17 * b + m + 8] = value
    some = count > 0
    return CellTest(
        margin=margin,
        time_bin=time_bin,
        n=count,
        predicted=np.where(some, predicted, np.nan),
        actual=np.where(some, wins / np.maximum(count, 1), np.nan),
        average_gap=0.031,
        trailing_bias=0.012,
        passed=True,
    )


SOLVER_CASES: dict[str, CellTest] = {
    "ordinary": _cells(),
    "empty-cells": _cells(n={(0, -8): 0, (0, -7): 0, (0, 3): 0, (1, 0): 0, (2, 7): 0, (2, 8): 0}),
    "all-won-or-lost": _cells(
        n={(0, -8): 4, (0, 8): 4, (1, -8): 1, (1, 8): 1, (2, -8): 60, (2, 8): 60},
        won={(0, -8): 4, (0, 8): 0, (1, -8): 1, (1, 8): 0, (2, -8): 60, (2, 8): 60},
    ),
    "one-possession-each": _cells(n={(b, m): 1 for b in range(3) for m in range(-8, 9)}),
    "alone-between-empty-cells": _cells(n={(1, -5): 0, (1, -3): 0, (2, -7): 0, (0, 7): 0}),
    "empty-panel": _cells(n={(2, m): 0 for m in range(-8, 9)}),
}


def _panel(fig: Figure, title: str) -> Axes:
    (ax,) = [ax for ax in fig.axes if ax.get_title() == title]
    return ax


def _xy(line: Line2D) -> NDArray[np.float64]:
    """The points of ``line`` that show, one (x, y) row each."""
    xy = np.column_stack([np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)])
    return np.asarray(xy[np.isfinite(xy).all(axis=1)])


def _games(ax: Axes) -> tuple[Line2D, LineCollection]:
    """The dots for real games and their interval bars."""
    (container,) = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    dots, caps, (bars,) = container.lines
    assert not caps and isinstance(dots, Line2D)
    return dots, bars


def _solver_lines(ax: Axes) -> list[Line2D]:
    return [ln for ln in ax.get_lines() if ln.get_color() == PALETTE["blue"]]


def _figure_texts(fig: Figure) -> list[Text]:
    """Every text a reader sees in a figure of several panels."""
    texts = [t for legend in fig.legends for t in legend.get_texts()] + list(fig.texts)
    for ax in fig.axes:
        texts += [*_plot_texts(ax), ax.title, ax.xaxis.label, ax.yaxis.label]
        for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            texts += [t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi]
    return [t for t in texts if t.get_text() and t.get_visible()]


@pytest.mark.parametrize("case", list(SOLVER_CASES))
def test_solver_check_draws_each_cell_in_its_panel(case: str) -> None:
    test = SOLVER_CASES[case]
    fig = solver_check_figure(test)
    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes] == PANELS
    for b, title in enumerate(PANELS):
        ax = _panel(fig, title)
        cell = (test.time_bin == b) & (test.n > 0)
        dots, _ = _games(ax)
        np.testing.assert_allclose(
            _xy(dots).reshape(-1, 2),
            np.column_stack([test.margin[cell], 100 * test.actual[cell]]),
        )
        assert dots.get_linestyle() == "None" and dots.get_marker() == "o"
        # Every prediction shows, on the line or as the mark of a cell between two empty ones.
        shown = {tuple(np.round(p, 9)) for ln in _solver_lines(ax) for p in _xy(ln)}
        want = np.column_stack([test.margin[cell], 100 * test.predicted[cell]])
        assert shown == {tuple(np.round(p, 9)) for p in want}


def test_solver_check_takes_the_result_of_cell_test() -> None:
    # Trailing by 3 with 10 s left: predicted 0.1, won 1 of 4. Ahead by 2 with 90 s left:
    # predicted 0.7, won 4 of 5.
    start, margin = np.array([10] * 4 + [90] * 5), np.array([-3] * 4 + [2] * 5)
    won = np.array([True, False, False, False, True, True, True, True, False])
    games = ClosePossessions(
        game=np.arange(9), season=np.full(9, "made-up"), start_s=start, margin=margin, won=won
    )
    fig = solver_check_figure(cell_test(np.array([0.1] * 4 + [0.7] * 5), games))
    for title, dot, solver in (
        ("1 to 24 s left", [-3, 25], [-3, 10]),
        ("61 to 120 s left", [2, 80], [2, 70]),
    ):
        ax = _panel(fig, title)
        np.testing.assert_allclose(_xy(_games(ax)[0]), [dot])
        shown = np.vstack([_xy(ln) for ln in _solver_lines(ax)])
        np.testing.assert_allclose(np.unique(shown, axis=0), [solver])
    assert len(_xy(_games(_panel(fig, "25 to 60 s left"))[0])) == 0


def test_solver_check_shares_a_0_to_100_percent_axis() -> None:
    fig = solver_check_figure(SOLVER_CASES["ordinary"])
    fig.draw_without_rendering()
    first = fig.axes[0]
    assert first.get_ylabel() == "win chance (%)"
    xlabels = [ax.get_xlabel() for ax in fig.axes if ax.get_xlabel()]
    assert xlabels == ["offense's lead at the start of the possession (points)"]
    for ax in fig.axes:
        assert ax.get_shared_y_axes().joined(ax, first)
        assert ax.get_ylim() == (0.0, 100.0)
        x0, x1 = ax.get_xlim()
        assert -9 < x0 < -8 and 8 < x1 < 9
        assert {-8, 0, 8} <= set(ax.get_xticks())
    ticks = [t.get_text() for t in first.get_yticklabels()]
    assert ticks[0] == "0%" and ticks[-1] == "100%"


def test_solver_check_leaves_empty_cells_out() -> None:
    fig = solver_check_figure(SOLVER_CASES["empty-cells"])
    for title, empty in zip(PANELS, ([-8, -7, 3], [0], [7, 8]), strict=True):
        ax = _panel(fig, title)
        dots, bars = _games(ax)
        kept = sorted(set(range(-8, 9)) - set(empty))
        assert list(_xy(dots)[:, 0]) == kept
        assert [seg[0][0] for seg in bars.get_segments()] == kept
        # No stroke of the solver's line passes over an empty cell.
        for ln in _solver_lines(ax):
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            both = np.isfinite(y[:-1]) & np.isfinite(y[1:])
            assert np.all(np.diff(x)[both] == 1)


def test_empty_cells_stay_empty_whatever_their_values() -> None:
    test = SOLVER_CASES["empty-cells"]
    filled = replace(
        test,
        predicted=np.nan_to_num(test.predicted, nan=0.5),
        actual=np.nan_to_num(test.actual, nan=0.5),
    )
    for title in PANELS:
        a, b = (_panel(solver_check_figure(t), title) for t in (test, filled))
        np.testing.assert_array_equal(_xy(_games(a)[0]), _xy(_games(b)[0]))
        for one, other in zip(_solver_lines(a), _solver_lines(b), strict=True):
            np.testing.assert_array_equal(_xy(one), _xy(other))


def test_a_cell_between_two_empty_ones_still_shows_the_solver() -> None:
    fig = solver_check_figure(SOLVER_CASES["alone-between-empty-cells"])
    for title, alone in zip(PANELS, ([8], [-4], [-8]), strict=True):
        marks = [ln for ln in _solver_lines(_panel(fig, title)) if ln.get_marker() != "None"]
        assert [x for ln in marks for x in _xy(ln)[:, 0]] == alone


@pytest.mark.parametrize("case", ["ordinary", "all-won-or-lost", "one-possession-each"])
def test_bars_are_95_percent_wilson_intervals(case: str) -> None:
    test = SOLVER_CASES[case]
    fig = solver_check_figure(test)
    for b, title in enumerate(PANELS):
        _, bars = _games(_panel(fig, title))
        cells = np.flatnonzero(test.time_bin == b)
        for i, segment in zip(cells, bars.get_segments(), strict=True):
            won = round(test.actual[i] * test.n[i])
            want = binomtest(won, int(test.n[i])).proportion_ci(0.95, method="wilson")
            np.testing.assert_allclose(segment[:, 0], test.margin[i])
            np.testing.assert_allclose(segment[:, 1], [100 * want.low, 100 * want.high], atol=1e-9)
            assert segment[:, 1].min() >= 0 and segment[:, 1].max() <= 100


def test_marks_at_0_and_100_percent_show_in_full() -> None:
    fig = solver_check_figure(SOLVER_CASES["all-won-or-lost"])
    for title in PANELS:
        dots, _ = _games(_panel(fig, title))
        assert {0.0, 100.0} & set(_xy(dots)[:, 1])
        assert not dots.get_clip_on()
        assert not any(ln.get_clip_on() for ln in _solver_lines(_panel(fig, title)))


def test_solver_check_names_both_series_once() -> None:
    fig = solver_check_figure(SOLVER_CASES["ordinary"])
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "solver",
        "real games, with 95% intervals",
    ]
    line, games = legend.legend_handles
    assert isinstance(line, Line2D) and line.get_color() == PALETTE["blue"]
    assert line.get_linestyle() == "-"
    assert games is not None and not isinstance(games, Line2D)  # a dot with its bar


def test_solver_check_prints_no_verdict() -> None:
    for passed in (True, False):
        fig = solver_check_figure(replace(SOLVER_CASES["ordinary"], passed=passed))
        words = " ".join(t.get_text() for t in _figure_texts(fig)).lower()
        assert "solver" in words
        assert not any(w in words for w in ("pass", "fail", "gap", "bias", "3.1", "1.2"))


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("case", list(SOLVER_CASES))
def test_solver_check_text_is_clear_of_everything(case: str, scale: int) -> None:
    fig = solver_check_figure(SOLVER_CASES[case])
    fig.set_dpi(scale * fig.dpi)
    fig.draw_without_rendering()
    texts = _figure_texts(fig)
    assert len(texts) >= 3 + 2 + 2 + 5 + 3 * 5  # titles, axis labels, legend, y ticks, x ticks
    boxes = [t.get_window_extent() for t in texts]
    for i, (text, box) in enumerate(zip(texts, boxes, strict=True)):
        name = text.get_text()
        assert fig.bbox.x0 <= box.x0 and box.x1 <= fig.bbox.x1, name
        assert fig.bbox.y0 <= box.y0 and box.y1 <= fig.bbox.y1, name
        assert not any(box.overlaps(other) for other in boxes[:i]), name
        for ax in fig.axes:
            lines = _solver_lines(ax)
            for ln in lines:
                path = ln.get_path().transformed(ln.get_transform())
                assert not path.intersects_bbox(box, filled=False), name
            dots, _ = _games(ax)
            reach = (dots.get_markersize() + dots.get_markeredgewidth()) / 2 * fig.dpi / 72
            for x, y in ax.transData.transform(_xy(dots)) if len(_xy(dots)) else ():
                around = Bbox.from_extents(x - reach, y - reach, x + reach, y + reach)
                assert not box.overlaps(around), name


def _with(values: NDArray[Any], i: int, value: float) -> NDArray[Any]:
    out = values.copy()
    out[i] = value
    return out


def _bad_cells() -> list[Any]:
    ok = SOLVER_CASES["ordinary"]
    return [
        pytest.param(replace(ok, n=ok.n[1:]), "test.n ", id="short-n"),
        pytest.param(replace(ok, actual=ok.actual[:, None]), "test.actual", id="2-d-actual"),
        pytest.param(replace(ok, margin=-ok.margin), "test.margin", id="reversed-margins"),
        pytest.param(replace(ok, time_bin=2 - ok.time_bin), "test.time_bin", id="reversed-bins"),
        pytest.param(replace(ok, n=_with(ok.n, 4, -1)), "test.n ", id="negative-n"),
        pytest.param(
            replace(ok, predicted=100 * ok.predicted), "test.predicted", id="percent-predicted"
        ),
        pytest.param(replace(ok, actual=100 * ok.actual), "test.actual", id="percent-actual"),
        pytest.param(
            replace(ok, predicted=_with(ok.predicted, 20, np.nan)), "test.predicted", id="nan"
        ),
        pytest.param(
            replace(ok, actual=_with(ok.actual, 20, -0.01)), "test.actual", id="negative-actual"
        ),
    ]


@pytest.mark.parametrize("bad,message", _bad_cells())
def test_bad_cells_raise(bad: CellTest, message: str) -> None:
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        solver_check_figure(bad)


# The change in comeback chances. Every number here is made up.

DEFICIT = np.arange(1, 13)
ANY_FOUL = "any defense may foul"


def _gain(peak: float, at: float, width: float, base: float = 0.0) -> NDArray[np.float64]:
    """Percentage points by deficit: a bump of height ``peak`` at ``at`` points behind."""
    return np.asarray(base + peak * np.exp(-(((DEFICIT - at) / width) ** 2)))


def _gain_band(center: NDArray[np.float64], half: float | NDArray[np.float64]) -> CurveBand:
    return CurveBand("not shown", center, center - half, center + half)


ORDINARY = {
    24: _gain_band(_gain(4.2, 4, 1.8), 0.1 + _gain(0.5, 4, 2)),
    60: _gain_band(_gain(3.1, 6, 2.8), 0.1 + _gain(0.4, 6, 3)),
    120: _gain_band(_gain(2.0, 8, 4.0), 0.1 + _gain(0.3, 8, 4)),
}
TOUCHING = {
    24: _gain_band(_gain(3.0, 5, 3), 0.3),
    60: _gain_band(_gain(3.1, 5.1, 3), 0.3),
    120: _gain_band(_gain(2.9, 5, 3.1), 0.3),
}
NEGATIVE = {
    24: _gain_band(_gain(-3.5, 4, 2, 0.4), 0.4),
    60: _gain_band(_gain(-1.5, 7, 3, 0.2), 0.4),
    120: _gain_band(_gain(1.0, 9, 3, -0.6), 0.4),
}
# Bands that miss their curves, which a percentile interval is free to do.
ABOVE_ITS_BAND = replace(ORDINARY[24], low=0.5 * ORDINARY[24].low, high=0.7 * ORDINARY[24].high)
BELOW_ITS_BAND = replace(ORDINARY[60], low=1.3 * ORDINARY[60].high, high=1.6 * ORDINARY[60].high)
IN_AND_OUT = replace(  # inside at deficits 1 to 4, above its band at 5 to 8 and below it after that
    ORDINARY[120],
    low=ORDINARY[120].center + np.repeat([-0.4, -0.9, 0.3], 4),
    high=ORDINARY[120].center + np.repeat([0.4, -0.3, 0.9], 4),
)
MISSED = {
    "above-its-band": {**ORDINARY, 24: ABOVE_ITS_BAND},
    "below-its-band": {**ORDINARY, 60: BELOW_ITS_BAND},
    "in-and-out": {**ORDINARY, 120: IN_AND_OUT},
    "every-band-missed": {24: ABOVE_ITS_BAND, 60: BELOW_ITS_BAND, 120: IN_AND_OUT},
}
ORDINARY_ANY = {24: _gain(2.6, 4, 1.7), 60: _gain(2.3, 6, 2.7), 120: _gain(1.7, 8, 3.9)}

GAIN_CASES: dict[str, Callable[[], Figure]] = {
    "ordinary": lambda: comeback_gain_figure(DEFICIT, ORDINARY, also=ORDINARY_ANY),
    "no-dashes": lambda: comeback_gain_figure(DEFICIT, ORDINARY),
    "nearly-touching": lambda: comeback_gain_figure(
        DEFICIT, TOUCHING, also={s: c.center - 0.1 for s, c in TOUCHING.items()}
    ),
    "wide-band": lambda: comeback_gain_figure(
        DEFICIT,
        {**ORDINARY, 24: _gain_band(_gain(4.2, 4, 1.8), 6.0)},
        also=ORDINARY_ANY,
    ),
    "negative": lambda: comeback_gain_figure(
        DEFICIT, NEGATIVE, also={s: 0.7 * c.center for s, c in NEGATIVE.items()}
    ),
    "no-change": lambda: comeback_gain_figure(
        DEFICIT,
        {s: _gain_band(np.zeros(12), 0.0) for s in (24, 60)},
        also={s: np.zeros(12) for s in (24, 60)},
    ),
    "one-curve": lambda: comeback_gain_figure(
        DEFICIT, {24: ORDINARY[24]}, also={24: ORDINARY_ANY[24]}
    ),
    "four-curves": lambda: comeback_gain_figure(
        DEFICIT,
        {**ORDINARY, 12: _gain_band(_gain(5.5, 3.5, 1.2), 0.5)},
        also={**ORDINARY_ANY, 12: _gain(3.5, 3.5, 1.2)},
    ),
    **{
        case: lambda gains=gains: comeback_gain_figure(DEFICIT, gains, also=ORDINARY_ANY)
        for case, gains in MISSED.items()
    },
}


def _drawn(fig: Figure, values: NDArray[np.float64], linestyle: str) -> Line2D:
    """The one line of that style with ``values`` at every deficit."""
    found = [
        ln
        for ln in fig.axes[0].get_lines()
        if ln.get_linestyle() == linestyle
        and len(_xy(ln)) == len(values)
        and np.allclose(_xy(ln), np.column_stack([np.arange(1, len(values) + 1), values]))
    ]
    assert len(found) == 1
    return found[0]


def _solid_curves(fig: Figure) -> dict[str, Line2D]:
    """The curves of ``gains`` by color. The zero line has no markers, so it is not one."""
    lines = [ln for ln in fig.axes[0].get_lines() if ln.get_marker() != "None"]
    return {str(ln.get_color()): ln for ln in lines if ln.get_linestyle() == "-"}


def test_gains_are_drawn_in_percentage_points_with_a_dot_at_each_deficit() -> None:
    fig = GAIN_CASES["ordinary"]()
    (ax,) = fig.axes
    lines = [_drawn(fig, curve.center, "-") for curve in ORDINARY.values()]
    for ln in lines:
        assert ln.get_marker() not in ("None", "", None) and ln.get_markevery() is None
        assert ln.get_markersize() >= 4
    # A color and a marker shape of its own for each curve.
    assert len({ln.get_color() for ln in lines}) == 3
    assert len({ln.get_marker() for ln in lines}) == 3
    assert ax.get_ylabel() == "change in win chance (percentage points)"
    assert "deficit" in ax.get_xlabel() and "(points)" in ax.get_xlabel()
    fig.draw_without_rendering()
    x0, x1 = ax.get_xlim()
    ticks = [t.label1.get_text() for t in ax.xaxis.get_major_ticks() if x0 <= t.get_loc() <= x1]
    assert ticks == [str(d) for d in DEFICIT]


LUMINANCE_FLOOR = 0.1  # two grays closer than this look alike; black is 0 and white is 1
SIMILAR_SHAPES = [set("sDd"), set("^v<>"), set("ohH8p"), set("XP*x+")]


def _luminance(color: str) -> float:
    """What is left of a color in grayscale, from 0 to 1 (Rec. 601)."""
    r, g, b = to_rgba(color)[:3]
    return float(0.299 * r + 0.587 * g + 0.114 * b)


def test_gain_curves_can_be_told_apart_in_grayscale() -> None:
    fig = GAIN_CASES["four-curves"]()
    styles = [(color, str(ln.get_marker())) for color, ln in _solid_curves(fig).items()]
    assert len(styles) == 4
    for i, j in combinations(range(4), 2):
        (color, marker), (other_color, other_marker) = styles[i], styles[j]
        assert marker != other_marker
        close = abs(_luminance(color) - _luminance(other_color)) < LUMINANCE_FLOOR
        similar = any({marker, other_marker} <= shapes for shapes in SIMILAR_SHAPES)
        assert not (close and similar), (styles[i], styles[j])
        if j == 3:  # the fourth curve has both cues to itself
            assert not close and not similar, (styles[i], styles[j])
    # A shape with notches closes up into a blob when it is small, hollow ones first.
    notched = [ln for ln in fig.axes[0].get_lines() if str(ln.get_marker()) in "XP*"]
    assert all(ln.get_markersize() >= 8 for ln in notched)


def test_gain_bands_cover_low_to_high_in_the_order_of_the_keys() -> None:
    for gains in (ORDINARY, dict(reversed(ORDINARY.items())), *MISSED.values()):
        fig = comeback_gain_figure(DEFICIT, gains)
        bands = _shading(fig)
        curves = list(_solid_curves(fig).values())
        assert len(bands) == len(curves) == 3
        for band, ln, curve in zip(bands, curves, gains.values(), strict=True):
            np.testing.assert_allclose(_xy(ln)[:, 1], curve.center)
            assert to_rgba(str(ln.get_color()))[:3] == tuple(band.get_facecolor()[0][:3])
            corners = {tuple(np.round(v, 9)) for v in band.get_paths()[0].vertices}
            for edge in (curve.low, curve.high):
                assert {tuple(np.round(v, 9)) for v in np.column_stack([DEFICIT, edge])} <= corners


@pytest.mark.parametrize("case", ["ordinary", "no-dashes", "one-curve", "four-curves", *MISSED])
def test_each_gain_curve_is_named_beside_it_by_its_seconds(case: str) -> None:
    fig = GAIN_CASES[case]()
    fig.draw_without_rendering()
    curves = _solid_curves(fig)
    texts = fig.axes[0].texts
    want = {"one-curve": {24}, "four-curves": {12, 24, 60, 120}}.get(case, {24, 60, 120})
    assert {t.get_text() for t in texts} == {f"{s} s left" for s in want}
    for text in texts:
        own = curves[text.get_color()]
        seconds = int(text.get_text().split()[0])
        center = {**ORDINARY, 12: _gain_band(_gain(5.5, 3.5, 1.2), 0.5)}[seconds].center
        np.testing.assert_allclose(_xy(own)[:, 1], center)


@pytest.mark.parametrize("case", list(GAIN_CASES))
def test_each_gain_label_is_clearly_nearest_to_its_own_curve(case: str) -> None:
    fig = GAIN_CASES[case]()
    fig.draw_without_rendering()
    for text in fig.axes[0].texts:
        own = _gap_pt(fig, text, _solid_curves(fig)[str(text.get_color())])
        for ln in fig.axes[0].get_lines():
            if ln.get_marker() != "None" and ln.get_color() != text.get_color():
                assert own + 2.5 < _gap_pt(fig, text, ln), text.get_text()


def test_gain_labels_sit_by_the_largest_change() -> None:
    for case, peaks in (("ordinary", {24: 4, 60: 6, 120: 8}), ("negative", {24: 4, 60: 7})):
        fig = GAIN_CASES[case]()
        fig.draw_without_rendering()
        for seconds, peak in peaks.items():
            box = _box_ft(fig.axes[0], _text(fig, f"{seconds} s left"))  # x in points behind
            assert box.x0 - 0.75 <= peak <= box.x1 + 0.75, (case, seconds)


def test_curves_too_close_for_a_label_are_in_the_legend_with_their_markers() -> None:
    fig = GAIN_CASES["nearly-touching"]()
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["24 s left", "120 s left", ANY_FOUL]
    assert [t.get_text() for t in ax.texts] == ["60 s left"]
    for seconds, handle in zip((24, 120), legend.legend_handles, strict=False):
        own = _drawn(fig, TOUCHING[seconds].center, "-")
        assert isinstance(handle, Line2D)
        assert (handle.get_color(), handle.get_marker()) == (own.get_color(), own.get_marker())


def test_a_zero_line_runs_across_the_gains() -> None:
    for make in GAIN_CASES.values():
        ax = make().axes[0]
        zero = [
            ln
            for ln in ax.get_lines()
            if ln.get_marker() == "None" and ln.get_linestyle() == "-" and not _xy(ln)[:, 1].any()
        ]
        assert len(zero) == 1
        assert (_xy(zero[0])[0, 0], _xy(zero[0])[-1, 0]) == ax.get_xlim()
        lo, hi = ax.get_ylim()
        assert lo < 0 < hi


def test_also_draws_one_dashed_curve_per_key_in_the_same_color() -> None:
    # The keys of ``also`` come in another order than those of ``gains``.
    shuffled = {s: ORDINARY_ANY[s] for s in (120, 24, 60)}
    for also in (ORDINARY_ANY, shuffled):
        fig = comeback_gain_figure(DEFICIT, ORDINARY, also=also)
        for s, values in ORDINARY_ANY.items():
            solid, dashed = _drawn(fig, ORDINARY[s].center, "-"), _drawn(fig, values, "--")
            assert dashed.get_color() == solid.get_color()
            assert dashed.get_marker() == solid.get_marker()
            assert dashed.get_markerfacecolor() == "white" != solid.get_markerfacecolor()
        assert sum(ln.get_linestyle() == "--" for ln in fig.axes[0].get_lines()) == 3


@pytest.mark.parametrize("case", list(GAIN_CASES))
def test_dashes_have_one_legend_entry(case: str) -> None:
    fig = GAIN_CASES[case]()
    legend = fig.axes[0].get_legend()
    names = [t.get_text() for t in legend.get_texts()] if legend is not None else []
    assert names.count(ANY_FOUL) == (0 if case == "no-dashes" else 1)
    if case != "no-dashes":
        assert legend is not None
        handle = legend.legend_handles[names.index(ANY_FOUL)]
        assert isinstance(handle, Line2D) and handle.get_linestyle() == "--"
        # It stands for the dashes of every color, so it has none of their colors.
        assert handle.get_color() not in _solid_curves(fig)
    # Each curve is named exactly once, beside it or in the legend.
    seconds = [t.get_text() for t in _plot_texts(fig.axes[0]) if t.get_text().endswith(" s left")]
    assert len(seconds) == len(set(seconds)) == len(_solid_curves(fig))


@pytest.mark.parametrize("case", [k for k in GAIN_CASES if k != "no-dashes"])
def test_the_legend_sits_above_everything_drawn(case: str) -> None:
    fig = GAIN_CASES[case]()
    fig.draw_without_rendering()
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend is not None
    highest = max(
        *(_xy(ln)[:, 1].max() for ln in ax.get_lines()),
        *(band.get_paths()[0].vertices[:, 1].max() for band in _shading(fig)),
    )
    assert legend.get_window_extent().y0 > ax.transData.transform((1.0, highest))[1]


@pytest.mark.parametrize("also", [None, {}])
def test_no_legend_entry_without_dashes(also: dict[int, NDArray[np.float64]] | None) -> None:
    fig = comeback_gain_figure(DEFICIT, ORDINARY, also=also)
    assert not any(ln.get_linestyle() == "--" for ln in fig.axes[0].get_lines())
    assert all(t.get_text() != ANY_FOUL for t in _plot_texts(fig.axes[0]))


@pytest.mark.parametrize("case", list(GAIN_CASES))
def test_gain_axis_holds_everything_and_signs_its_ticks(case: str) -> None:
    fig = GAIN_CASES[case]()
    fig.draw_without_rendering()
    ax = fig.axes[0]
    lo, hi = ax.get_ylim()
    for ln in ax.get_lines():
        assert lo < _xy(ln)[:, 1].min() and _xy(ln)[:, 1].max() < hi
    for band in _shading(fig):
        y = band.get_paths()[0].vertices[:, 1]
        assert lo < y.min() and y.max() < hi
    ticks = {t.get_loc(): t.label1.get_text() for t in ax.yaxis.get_major_ticks()}
    shown = {loc: text for loc, text in ticks.items() if lo <= loc <= hi}
    assert len(shown) >= 3
    for loc, text in shown.items():
        sign = "" if abs(loc) < 1e-9 else "+" if loc > 0 else "\u2212"
        assert text == f"{sign}{abs(round(loc, 9)):g}"


def test_a_flat_result_does_not_fill_the_gain_axis() -> None:
    noise = 1e-12 * np.cos(DEFICIT)
    lo, hi = comeback_gain_figure(DEFICIT, {24: _gain_band(noise, 0.0)}).axes[0].get_ylim()
    assert hi - lo >= 0.5


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("case", list(GAIN_CASES))
def test_gain_labels_are_clear_of_everything(case: str, scale: int) -> None:
    fig = GAIN_CASES[case]()
    fig.set_dpi(scale * fig.dpi)
    _check_texts_are_apart_and_inside(fig)
    _check_no_line_or_marker_runs_through_a_label(fig)


@pytest.mark.parametrize(
    "make",
    [
        *(pytest.param(lambda t=t: solver_check_figure(t), id=k) for k, t in SOLVER_CASES.items()),
        *(pytest.param(f, id=f"gain-{k}") for k, f in GAIN_CASES.items()),
    ],
)
def test_late_game_text_is_readable_on_a_phone(make: Callable[[], Figure]) -> None:
    fig = make()
    sizes = [t.get_fontsize() for t in _figure_texts(fig)]
    assert min(sizes) >= 9.0
    assert min(sizes) / 72 / fig.get_figwidth() * 350 >= 7.0  # px, on a screen 350 px wide


def _bad_gains() -> list[Any]:
    ok = ORDINARY[24]
    c = ok.center
    return [
        pytest.param({}, None, "gains must", id="no-gains"),
        pytest.param(dict.fromkeys(range(1, 6), ok), None, "gains must", id="five-gains"),
        pytest.param(
            {24: CurveBand("x", c[1:], ok.low, ok.high)}, None, "gains.24.*as deficit", id="short"
        ),
        pytest.param({24: CurveBand("x", _with_nan(c), ok.low, ok.high)}, None, "24.*NaN", id="n"),
        pytest.param({24: CurveBand("x", c, ok.low[1:], ok.high)}, None, "24.*as def", id="low"),
        pytest.param({24: CurveBand("x", c, ok.low, ok.high[1:])}, None, "24.*as def", id="high"),
        pytest.param({24: CurveBand("x", c, _with_nan(ok.low), ok.high)}, None, "24.*NaN", id="nl"),
        pytest.param(
            {24: CurveBand("x", c, ok.low, _with(ok.high, 3, np.inf))}, None, "24.*inf", id="inf"
        ),
        pytest.param(
            {24: CurveBand("x", c, _with(ok.low, 3, -np.inf), ok.high)}, None, "24.*inf", id="-inf"
        ),
        # One entry upside down, with the curve above, below and between its ends.
        *(
            pytest.param(
                {60: ok, 24: CurveBand("x", c, _with(c, 3, c[3] + a), _with(c, 3, c[3] + b))},
                None,
                "gains.24.*low <= high at",
                id=f"crossed-{where}",
            )
            for where, a, b in (("under", -0.1, -0.2), ("over", 0.2, 0.1), ("around", 0.1, -0.1))
        ),
        pytest.param({24: ok}, {24: c[1:]}, "also.24.*as deficit", id="short-also"),
        pytest.param({24: ok}, {24: _with_nan(c)}, "also.24.*NaN", id="nan-also"),
        pytest.param({24: ok}, {24: c, 60: c}, "also.*60", id="also-without-a-curve"),
    ]


@pytest.mark.parametrize("gains,also,message", _bad_gains())
def test_bad_gains_raise(gains: Any, also: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        comeback_gain_figure(DEFICIT, gains, also=also)


@pytest.mark.parametrize(
    "deficit",
    [DEFICIT[::-1], -DEFICIT[::-1], DEFICIT + 0.5, DEFICIT - 1, _with(1.0 * DEFICIT, 11, np.inf)],
    ids=["decreasing", "margins", "halves", "from-0", "infinite"],
)
def test_bad_deficits_raise(deficit: NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match="deficit"):
        comeback_gain_figure(deficit, ORDINARY)
