import matplotlib

matplotlib.use("Agg")

import io
from collections.abc import Callable, Iterator
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import StepPatch
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from numpy.typing import NDArray

from hoopopt import RadialZone, nba_2025_26
from hoopopt.data.synthetic import synthetic_shots
from hoopopt.reporting.plots import (
    PALETTE,
    CurveBand,
    accuracy_margin_figure,
    court_figure,
    data_cliff_figure,
    line_value_figure,
    shooter_concentration_figure,
)
from hoopopt.shots.binned import BinTable, fit_bins
from hoopopt.shots.selection import latest_season_labels, shooter_concentration, top_share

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
