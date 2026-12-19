"""Figures for the blog charts. Requires the ``plot`` extra (matplotlib).

Every function returns a ``Figure`` and leaves the backend and closing to the caller.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike, NDArray

from hoopopt.geometry import Court, arc_points, three_point_line_points
from hoopopt.rules import RuleSet
from hoopopt.shots.binned import BinTable
from hoopopt.shots.selection import ConcentrationTable, top_share
from hoopopt.simulation.compare import TIME_BINS_S, CellTest

PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "ink": "#333333",
    "muted": "#777777",
}

_GRID = "#e6e6e6"
_FONT = 9.5
_LANE_HALF_WIDTH_FT = 8.0  # 16 ft lane
_FREE_THROW_Y_FT = 13.75  # free-throw line, 19 ft from the baseline
_CENTER_CIRCLE_R_FT = 6.0
_RIM_R_FT = 0.75
_ARC_LABEL_DEG = 20.0  # arc labels sit this far off the court's centerline, sides alternating
_WHITE_BOX: dict[str, Any] = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0}


def _style(ax: Axes, *, grid: bool = True) -> None:
    ax.set_facecolor("white")
    if grid:
        ax.grid(True, color=_GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["muted"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=_FONT)
    ax.xaxis.label.set_color(PALETTE["ink"])
    ax.yaxis.label.set_color(PALETTE["ink"])
    ax.xaxis.label.set_fontsize(_FONT)
    ax.yaxis.label.set_fontsize(_FONT)
    ax.title.set_color(PALETTE["ink"])


def _new_figure(**kwargs: Any) -> Figure:
    fig = Figure(facecolor="white", **kwargs)
    return fig


def _regular(table: BinTable) -> slice:
    """All bins except the open-ended overflow bin, which has no finite upper edge."""
    return slice(0, len(table.lower_ft) - 1)


def _widest_gap(lo: float, hi: float, cuts: Sequence[float]) -> tuple[float, float]:
    """The widest interval of [lo, hi] that none of ``cuts`` falls inside."""
    pts = sorted({lo, hi, *(c for c in cuts if lo < c < hi)})
    return max(zip(pts[:-1], pts[1:], strict=True), key=lambda g: g[1] - g[0])


def _rate_series(
    ax: Axes,
    centers: NDArray[np.float64],
    t: BinTable,
    sl: slice,
    color: str,
    hollow_label: str,
) -> Line2D:
    """Supported bins: solid line and credible band. Unsupported bins with attempts: hollow
    markers, labeled ``hollow_label``. Bins with no attempts: nothing. Returns the line that
    holds the hollow markers."""
    has_data = t.attempts[sl] > 0
    sup = t.supported[sl] & has_data
    rate = t.smoothed_rate[sl]
    ax.fill_between(
        centers,
        np.where(sup, t.cred_low[sl], np.nan),
        np.where(sup, t.cred_high[sl], np.nan),
        color=color,
        alpha=0.2,
        linewidth=0,
    )
    ax.plot(
        centers, np.where(sup, rate, np.nan), color=color, linewidth=1.6, marker="o", markersize=3.5
    )
    hollow = ~sup & has_data & np.isfinite(rate)
    (line,) = ax.plot(
        centers,
        np.where(hollow, rate, np.nan),
        linestyle="none",
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor=color,
        label=hollow_label,
    )
    return line


def data_cliff_figure(
    normal: BinTable,
    period_end: BinTable,
    *,
    lines_ft: Sequence[float] = (23.75, 30.0, 32.0, 36.0, 40.0),
    xlim_ft: tuple[float, float] | None = None,
    support_limit_ft: float | None = None,
    period_end_s: float = 3.0,
) -> Figure:
    """Attempts (log scale) and smoothed make rate by distance, normal play vs period-end.

    Both tables must share bin edges. ``period_end_s`` is the cutoff the period-end table
    was built with (``add_strata(period_end_s=...)``); it is used only in the legend label.
    The open-ended overflow bin is not drawn, and ``xlim_ft`` defaults to 22 ft through the
    upper edge of the last regular bin. Hollow markers (bins with attempts but below the
    table's ``min_support``) get a legend entry per series that shows any.
    """
    if not (
        np.array_equal(normal.lower_ft, period_end.lower_ft)
        and np.array_equal(normal.upper_ft, period_end.upper_ft)
    ):
        raise ValueError("normal and period_end tables must have the same bin edges")
    fig = _new_figure(figsize=(8.0, 6.4))
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    sl = _regular(normal)
    lower = normal.lower_ft[sl]
    edges = np.append(lower, normal.upper_ft[sl][-1])
    centers = (lower + normal.upper_ft[sl]) / 2
    if xlim_ft is None:
        xlim_ft = (22.0, float(edges[-1]))

    def _attempts(t: BinTable) -> NDArray[np.float64]:
        a = t.attempts[sl].astype(np.float64)
        a[a == 0] = np.nan  # zero cannot be drawn on a log axis
        return a

    # baseline=None: no vertical edge down to the axis where the steps end.
    top.stairs(
        _attempts(normal),
        edges,
        baseline=None,
        color=PALETTE["blue"],
        linewidth=1.6,
        label="Normal play",
    )
    top.stairs(
        _attempts(period_end),
        edges,
        baseline=None,
        color=PALETTE["vermillion"],
        linewidth=1.6,
        label=f"Period-end (≤{period_end_s:g} s left)",
    )
    top.set_yscale("log")
    top.set_ylabel("Attempts per 1 ft bin (log scale)")
    top.legend(loc="upper right", frameon=False, fontsize=_FONT)

    in_view = (centers >= xlim_ft[0]) & (centers <= xlim_ft[1])
    hollow_handles: list[Line2D] = []
    for table, color, name in (
        (normal, PALETTE["blue"], "Normal play"),
        (period_end, PALETTE["vermillion"], "Period-end"),
    ):
        label = f"{name}, below minimum support (<{table.min_support} attempts)"
        hollow = _rate_series(bottom, centers, table, sl, color, label)
        if np.isfinite(np.asarray(hollow.get_ydata(), dtype=np.float64)[in_view]).any():
            hollow_handles.append(hollow)
    if hollow_handles:
        # An opaque frame, so the dashed lines in the shaded region do not run through it.
        bottom.legend(
            handles=hollow_handles,
            loc="upper right",
            fontsize=_FONT,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=1.0,
        )
    bottom.set_ylabel("Smoothed make rate")
    bottom.set_xlabel("Shot distance from the rim (ft)")
    bottom.set_xlim(*xlim_ft)

    for ax in (top, bottom):
        _style(ax)
        for x in lines_ft:
            if xlim_ft[0] <= x <= xlim_ft[1]:
                ax.axvline(x, color=PALETTE["muted"], linestyle="--", linewidth=0.9, zorder=1)
        if support_limit_ft is not None and support_limit_ft < xlim_ft[1]:
            ax.axvspan(support_limit_ft, xlim_ft[1], color="#eeeeee", zorder=0)
    for x in lines_ft:
        if xlim_ft[0] <= x <= xlim_ft[1]:
            top.annotate(
                f"{x:g}",
                (x, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=PALETTE["muted"],
            )
    if support_limit_ft is not None and support_limit_ft < xlim_ft[1]:
        # Center the label in the widest stretch of shading that no dashed line crosses.
        visible = [x for x in lines_ft if xlim_ft[0] <= x <= xlim_ft[1]]
        gap = _widest_gap(support_limit_ft, xlim_ft[1], visible)
        top.text(
            sum(gap) / 2,
            0.6,
            "normal play below\nminimum support",
            transform=top.get_xaxis_transform(),
            ha="center",
            va="center",
            multialignment="center",
            fontsize=8.5,
            color=PALETTE["muted"],
        )
    fig.subplots_adjust(hspace=0.12, top=0.93, left=0.1, right=0.97, bottom=0.09)
    return fig


def _draw_court(ax: Axes, court: Court, y_max_ft: float) -> None:
    ink = PALETTE["ink"]
    hw = court.half_width_ft
    base = court.baseline_y_ft
    kw: dict[str, Any] = {"color": ink, "linewidth": 1.0}
    ax.plot([-hw, hw, hw, -hw, -hw], [base, base, y_max_ft, y_max_ft, base], **kw)
    mid = court.midcourt_y_ft
    if mid <= y_max_ft:
        ax.plot([-hw, hw], [mid, mid], **kw)
        t = np.linspace(0, 2 * np.pi, 120)
        ax.plot(
            _CENTER_CIRCLE_R_FT * np.cos(t),
            mid + _CENTER_CIRCLE_R_FT * np.sin(t),
            **kw,
        )
    lane = _LANE_HALF_WIDTH_FT
    ax.plot([-lane, -lane, lane, lane], [base, _FREE_THROW_Y_FT, _FREE_THROW_Y_FT, base], **kw)
    ax.add_patch(Circle((0, 0), _RIM_R_FT, fill=False, edgecolor=ink, linewidth=1.0))


def court_figure(
    x_ft: ArrayLike,
    y_ft: ArrayLike,
    ruleset: RuleSet,
    *,
    extra_arcs_ft: Sequence[float] = (),
    min_distance_ft: float = 22.0,
    support_limit_ft: float | None = None,
    y_max_ft: float = 50.0,
    gridsize: int = 45,
) -> Figure:
    """Half court with a log-scale hexbin of long attempts and the candidate scoring arcs.

    When no shot is at least ``min_distance_ft`` out and inside the drawn court, the hexbin
    and its colorbar are left out and the court and arcs are still drawn.
    """
    court = ruleset.court
    x = np.asarray(x_ft, dtype=np.float64)
    y = np.asarray(y_ft, dtype=np.float64)
    hw = court.half_width_ft
    keep = np.isfinite(x) & np.isfinite(y) & (np.hypot(x, y) >= min_distance_ft)
    keep &= (np.abs(x) <= hw) & (y >= court.baseline_y_ft) & (y <= y_max_ft)

    fig = _new_figure(figsize=(7.0, 7.4))
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")
    if keep.any():  # LogNorm has no valid limits for an empty hexbin
        hb = ax.hexbin(
            x[keep],
            y[keep],
            gridsize=gridsize,
            extent=(-hw, hw, court.baseline_y_ft, y_max_ft),
            norm=LogNorm(),
            mincnt=1,
            cmap="Blues",
            linewidths=0.2,
            edgecolors="none",
        )
        cbar = fig.colorbar(hb, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label(
            f"Attempts per hexagon beyond {min_distance_ft:g} ft (log scale)", fontsize=_FONT
        )
        cbar.ax.tick_params(labelsize=_FONT, colors=PALETTE["muted"])

    _draw_court(ax, court, y_max_ft)
    r3 = ruleset.three_point.radius_ft
    tx, ty = three_point_line_points(court, r3, ruleset.three_point.corner_ft)
    ax.plot(tx, ty, color=PALETTE["ink"], linewidth=1.4)
    ax.text(  # inside the arc, low enough that the label's corners clear the line
        0.0,
        r3 - 1.5,
        f"3-pt line \u00b7 {r3:g} ft",
        ha="center",
        va="top",
        fontsize=8.5,
        color=PALETTE["ink"],
        bbox=_WHITE_BOX,
    )

    def _arc(radius: float, label: str, color: str, linestyle: str, side: float) -> None:
        ax_, ay_ = arc_points(court, radius)
        inside = ay_ <= y_max_ft
        ax.plot(ax_[inside], ay_[inside], color=color, linewidth=1.8, linestyle=linestyle)
        # Label on the arc, _ARC_LABEL_DEG off the centerline on ``side``, clear of the
        # center circle; farther round if that point is above the drawn court.
        theta = np.deg2rad(_ARC_LABEL_DEG)
        top_y = y_max_ft - 1.0
        if radius * np.cos(theta) > top_y:
            theta = float(np.arccos(top_y / radius))
        ax.text(
            side * radius * np.sin(theta),
            radius * np.cos(theta),
            label,
            rotation=-side * np.rad2deg(theta),
            rotation_mode="anchor",
            ha="center",
            va="center",
            fontsize=8.5,
            color=color,
            bbox=_WHITE_BOX,
        )

    arcs = [
        (z.radius_ft, f"{z.points} pt \u00b7 {z.radius_ft:g} ft", PALETTE["vermillion"], "-")
        for z in ruleset.zones
    ] + [(r, f"{r:g} ft", PALETTE["green"], "--") for r in extra_arcs_ft]
    # Alternate sides by radius so neighbouring arcs' labels sit far apart.
    for i, (radius, label, color, linestyle) in enumerate(sorted(arcs, key=lambda a: a[0])):
        _arc(radius, label, color, linestyle, -1.0 if i % 2 == 0 else 1.0)

    if support_limit_ft is not None and support_limit_ft < y_max_ft:
        ax_, ay_ = arc_points(court, support_limit_ft)
        corners = [(hw, y_max_ft), (-hw, y_max_ft)]
        if support_limit_ft <= hw:  # arc ends on the baseline, so include the side strips
            corners = [(hw, court.baseline_y_ft), *corners, (-hw, court.baseline_y_ft)]
        poly = np.vstack([np.column_stack([ax_, ay_]), np.array(corners)])
        ax.add_patch(
            Polygon(
                poly,
                closed=True,
                fill=False,
                hatch="///",
                edgecolor=PALETTE["muted"],
                linewidth=0,
                alpha=0.5,
                zorder=0.5,
            )
        )
        ax.text(
            -hw + 1.0,
            y_max_ft - 1.0,
            f"Hatched: beyond {support_limit_ft:g} ft, normal play below minimum support",
            ha="left",
            va="top",
            fontsize=8.5,
            color=PALETTE["muted"],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
        )

    ax.set_aspect("equal")
    ax.set_xlim(-hw - 1, hw + 1)
    ax.set_ylim(court.baseline_y_ft - 1, y_max_ft + 2)
    ax.set_xlabel("Lateral position (ft)")
    ax.set_ylabel("Distance toward midcourt (ft)")
    _style(ax, grid=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig


def shooter_concentration_figure(
    table: ConcentrationTable, *, band_label: str, top_n: int = 15
) -> Figure:
    """Horizontal bars of attempt share for the ``top_n`` shooters in a distance band."""
    n = min(top_n, len(table.names))
    fig = _new_figure(figsize=(7.5, 0.34 * max(n, 4) + 1.6))
    ax = fig.add_subplot(111)
    ypos = np.arange(n)[::-1]
    shares = table.share[:n]
    ax.barh(ypos, shares, color=PALETTE["blue"], height=0.7)
    ax.set_yticks(ypos)
    ax.set_yticklabels(table.names[:n])
    xmax = float(np.max(shares)) if n else 1.0
    for yp, s, m, a in zip(ypos, shares, table.makes[:n], table.attempts[:n], strict=True):
        ax.text(
            s + 0.01 * xmax,
            yp,
            f"{int(m)}/{int(a)}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=PALETTE["muted"],
        )
    ax.set_xlim(0, xmax * 1.15 if n else 1.0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Share of attempts in the band (labels show makes/attempts)")
    ax.set_title(
        f"Top {n} shooters take {top_share(table, n):.1%} of {band_label} attempts",
        fontsize=11,
    )
    _style(ax)
    ax.grid(False, axis="y")
    fig.subplots_adjust(left=0.25, right=0.96, top=0.9, bottom=0.14)
    return fig


# Direct labels for the calibration figures and the comeback gains.

_LABEL_GAP_PT = 4.0  # clear space kept around a label
_LABEL_WIDE_GAP_PT = 10.0  # space kept from anything the label does not name, if there is room
_LABEL_REACH_PT = 24.0  # a label farther than this from its line goes in the legend instead
_LABEL_LEAD_PT = 3.0  # a label is nearer to its own line than to its rivals by this much
_LEGEND_ROW_PT = 15.0
_CURVE_COLORS = ("blue", "green", "muted")
_REQUIRED_STYLES = (("vermillion", "--"), ("ink", "-"), ("green", "-."))


@dataclass(frozen=True)
class CurveBand:
    """A curve with an interval around it, one entry per x value, and the name shown on it.

    ``low <= center <= high`` must hold at every entry, and the figures check it. In
    :func:`comeback_gain_figure` only ``low <= high`` must hold, and the band may miss the curve.
    ``center``, ``low`` and ``high`` share a unit: expected points per attempt for
    :func:`line_value_figure`, make probability (0 to 1) for :func:`accuracy_margin_figure`,
    percentage points of win chance for :func:`comeback_gain_figure`, which names its curves
    itself and does not show ``label``.
    """

    label: str
    center: NDArray[np.float64]
    low: NDArray[np.float64]
    high: NDArray[np.float64]


@dataclass(frozen=True)
class _Strip:
    """Something drawn from ``low`` to ``high`` at each ``x``, for labels to sit beside or avoid.

    A line or a marker has ``low == high`` and reaches ``radius`` farther on every side. A
    vertical line has one ``x`` and ``low < high``. ``rank`` orders what a label may cover when
    space runs out: 0 (lines, markers, text) never, 1 (uncertainty bands) last, 2 (other
    shading) first.
    """

    x: NDArray[np.float64]
    low: NDArray[np.float64]
    high: NDArray[np.float64]
    radius: float = 0.0
    rank: int = 0

    def extent(self, x0: float, x1: float) -> tuple[float, float] | None:
        """Lowest and highest point between ``x0`` and ``x1``, or None if it is not there."""
        a, b = max(x0, self.x[0] - self.radius), min(x1, self.x[-1] + self.radius)
        if a > b:
            return None
        xs = np.concatenate([[a], self.x[(self.x > a) & (self.x < b)], [b]])
        low = np.interp(xs, self.x, self.low).min() - self.radius
        high = np.interp(xs, self.x, self.high).max() + self.radius
        return float(low), float(high)


@dataclass(frozen=True)
class _Label:
    """Text that names ``handle`` and belongs right next to one of ``beside``.

    ``start`` is the preferred place along the strip, from 0 (left end) to 1 (right end).
    ``rivals`` are lines a reader could take it to name by mistake. With them, the last strip of
    ``beside`` must be the label's own line, and a spot counts only if it is clearly nearer to
    that line than to every rival.
    """

    text: str
    handle: Line2D
    color: str
    beside: tuple[_Strip, ...]
    start: float = 0.0
    rivals: tuple[_Strip, ...] = ()


def _in_pixels(ax: Axes, strip: _Strip) -> _Strip:
    """``strip`` with data coordinates turned into pixels and ``radius`` from points to pixels."""
    low = ax.transData.transform(np.column_stack([strip.x, strip.low]))
    high = ax.transData.transform(np.column_stack([strip.x, strip.high]))
    radius = strip.radius * ax.figure.dpi / 72
    return _Strip(low[:, 0], low[:, 1], high[:, 1], radius, strip.rank)


def _candidates(
    strip: _Strip,
    size: tuple[float, float],
    start: float,
    frame: tuple[float, float, float, float],
    gap: float,
    slide: float,
) -> Iterator[tuple[float, float, float, float]]:
    """Places for a label next to ``strip``, best first, all in pixels except ``start`` (0 to 1).

    Yields the label's lower left corner, then the bottom and top of the space between it and
    the strip. A vertical line gets places on both sides from the top down. Anything else gets
    places ``gap + slide`` above and below it, the one nearest ``start`` along the strip first.
    """
    w, h = size
    left, bottom, right, top = frame
    if len(strip.x) == 1 and strip.high[0] > strip.low[0]:
        away = strip.radius + gap
        for y0 in np.arange(top - h, bottom, -h / 2) if slide == 0 else ():
            for x0 in (strip.x[0] + away, strip.x[0] - away - w):
                yield float(x0), float(y0), 0.0, 0.0
        return
    along = np.linspace(0.0, 1.0, 21)
    along = along[np.argsort(np.abs(along - start), kind="stable")]
    ends = sorted((strip.x[0] - strip.radius, strip.x[-1] + strip.radius - w))
    for x0 in np.clip(ends[0] + along * (ends[1] - ends[0]), left, right - w):
        own = strip.extent(x0 - gap, x0 + w + gap)
        if own is not None:
            low, high = own
            yield float(x0), high + gap + slide, high, high + gap + slide
            yield float(x0), low - gap - slide - h, low - gap - slide, low


def _gap_to_line(line: _Strip, x0: float, x1: float, y0: float, y1: float) -> float:
    """Shortest vertical distance from a box to a line passing over or under it."""
    y = np.interp(np.linspace(x0, x1, 25), line.x, line.low)
    return float(np.maximum(y0 - y, y - y1).clip(min=0.0).min())


def _find_spot(
    size: tuple[float, float],
    start: float,
    beside: Sequence[_Strip],
    rivals: Sequence[_Strip],
    avoid: Sequence[tuple[_Strip, float]],
    frame: tuple[float, float, float, float],
    px_per_pt: float,
) -> tuple[float, float] | None:
    """Lower left corner of the nearest free spot next to one of ``beside``, if there is one.

    ``size`` is the label's width and height, ``start`` its preferred place along the strip
    (0 to 1), and ``avoid`` pairs each strip with the space to keep from it. A spot with a line
    or marker between it and its own strip does not count, nor does one that is not clearly
    nearer to the last of ``beside`` than to each line of ``rivals``. ``frame`` is the (left,
    bottom, right, top) to stay in. Everything but ``start`` is in pixels.
    """
    w, h = size
    gap = _LABEL_GAP_PT * px_per_pt
    left, bottom, right, top = frame
    for slide in np.arange(0.0, _LABEL_REACH_PT - _LABEL_GAP_PT + 0.1, 2.0) * px_per_pt:
        for strip in beside:
            for x0, y0, low, high in _candidates(strip, size, start, frame, gap, slide):
                x1, y1 = x0 + w, y0 + h
                if x0 < left or x1 > right or y0 < bottom or y1 > top:
                    continue
                for other, space in avoid:
                    near = other.extent(x0 - space, x1 + space)
                    if near is None:
                        continue
                    if near[0] < y1 + space and near[1] > y0 - space:
                        break
                    if other.rank == 0 and low < near[0] and near[1] < high:
                        break
                else:
                    limit = _gap_to_line(beside[-1], x0, x1, y0, y1) + _LABEL_LEAD_PT * px_per_pt
                    if all(_gap_to_line(line, x0, x1, y0, y1) >= limit for line in rivals):
                        return x0, y0
    return None


def _find_spots(
    ax: Axes,
    labels: Sequence[_Label],
    sizes: Sequence[tuple[float, float]],
    strips: Sequence[_Strip],
    top: float,
) -> list[tuple[float, float] | None]:
    """A free spot (pixels) for each label in turn, or None where a label does not fit.

    ``top`` is the highest y, in data units, that a label may reach.
    """
    px_per_pt = ax.figure.dpi / 72
    inset = _LABEL_GAP_PT * px_per_pt
    tight = 0.95 * inset  # just under the gap, so a label does not collide with its own line
    box = ax.bbox
    highest = float(ax.transData.transform((0.0, top))[1])
    frame = (box.x0 + inset, box.y0 + inset, box.x1 - inset, highest - inset)
    drawn = [(s, _in_pixels(ax, s)) for s in strips]
    spots: list[tuple[float, float] | None] = []
    for label, size in zip(labels, sizes, strict=True):
        beside = [_in_pixels(ax, s) for s in label.beside]
        rivals = [_in_pixels(ax, s) for s in label.rivals]
        spot = None
        # Clear of everything if possible, then over shading, then over bands; each time with
        # wide space around the label first.
        for rank, wide in product((2, 1, 0), (_LABEL_WIDE_GAP_PT * px_per_pt, tight)):
            avoid = [
                (px, tight if any(s is own for own in label.beside) else wide)
                for s, px in drawn
                if s.rank <= rank
            ]
            spot = _find_spot(size, label.start, beside, rivals, avoid, frame, px_per_pt)
            if spot is not None:
                x = np.array([spot[0], spot[0] + size[0]])
                y = np.full(2, spot[1])
                taken = _Strip(x, y, y + size[1])
                drawn.append((taken, taken))
                break
        spots.append(spot)
    return spots


def _draw_labels(
    ax: Axes,
    labels: Sequence[_Label],
    strips: Sequence[_Strip],
    legend_only: Sequence[Line2D] = (),
) -> None:
    """Write each label beside its line, clear of ``strips`` and of the other labels.

    A label that fits nowhere beside its line goes in a legend, and the y range grows upward to
    make room for it. ``legend_only`` handles always go there, under their own names. Call this
    last: it needs the final axes position and limits.
    """
    texts = [
        ax.text(0, 0, lb.text, color=lb.color, fontsize=_FONT, ha="left", va="bottom")
        for lb in labels
    ]
    boxes = [t.get_window_extent() for t in texts]
    sizes = [(b.width, b.height) for b in boxes]
    low, high = ax.get_ylim()
    height_pt = ax.bbox.height * 72 / ax.figure.dpi
    rows = 0
    while True:
        spots = _find_spots(ax, labels, sizes, strips, high)
        missing = [lb for lb, spot in zip(labels, spots, strict=True) if spot is None]
        needed = len(missing) + len(legend_only)
        if needed <= rows:
            break
        rows = needed
        room = height_pt - rows * _LEGEND_ROW_PT - 2 * _LABEL_GAP_PT
        ax.set_ylim(low, low + (high - low) * height_pt / room)
    for text, spot in zip(texts, spots, strict=True):
        if spot is None:
            text.remove()
        else:
            text.set_position(tuple(ax.transData.inverted().transform(spot)))
    if missing or legend_only:
        ax.legend(
            [*(lb.handle for lb in missing), *legend_only],
            [*(lb.text for lb in missing), *(str(h.get_label()) for h in legend_only)],
            loc="upper right",
            frameon=False,
            fontsize=_FONT,
        )


def _check_lengths(
    x: NDArray[np.float64], named: Mapping[str, ArrayLike], x_name: str = "radii_ft"
) -> None:
    if x.ndim != 1 or len(x) < 2 or not np.all(np.diff(x) > 0):
        raise ValueError(f"{x_name} must be a 1-D array of at least two increasing values")
    for name, values in named.items():
        v = np.asarray(values, dtype=np.float64)
        if v.shape != x.shape:
            raise ValueError(f"{name} must have the same length as {x_name}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{name} contains NaN or infinite values")


def _check_curve(
    x: NDArray[np.float64], curve: CurveBand, x_name: str = "radii_ft", *, may_miss: bool = False
) -> None:
    """Raise unless the band is in order and, without ``may_miss``, holds the curve everywhere."""
    parts = {"center": curve.center, "low": curve.low, "high": curve.high}
    _check_lengths(x, {f"{part} of {curve.label!r}": v for part, v in parts.items()}, x_name)
    low, center, high = (np.asarray(v) for v in (curve.low, curve.center, curve.high))
    if may_miss:
        if np.any(low > high):
            raise ValueError(f"{curve.label!r} must have low <= high at every entry of {x_name}")
    elif np.any(low > center) or np.any(center > high):
        raise ValueError(
            f"{curve.label!r} must have low <= center <= high at every entry of {x_name}"
        )


def _calibration_axes(radii: NDArray[np.float64]) -> tuple[Figure, Axes]:
    """One wide panel with the line's distance in feet along the bottom."""
    fig = _new_figure(figsize=(8.0, 4.8))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.11)
    margin = 0.02 * (radii[-1] - radii[0])  # room for a marker at either end
    ax.set_xlim(radii[0] - margin, radii[-1] + margin)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.set_xlabel("Distance of the four-point line from the rim (ft)")
    return fig, ax


def _set_y_range(ax: Axes, strips: Sequence[_Strip], cap: float = np.inf) -> None:
    """Limits that hold every strip and end on labeled ticks, within 0 and ``cap``."""
    low = min(float(np.min(s.low)) for s in strips)
    high = max(float(np.max(s.high)) for s in strips)
    margin = 0.05 * (high - low)
    ticks = MaxNLocator(nbins=7, steps=[1, 2, 5, 10]).tick_values(
        max(low - margin, 0.0), min(high + margin, cap)
    )
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def _draw_curve(
    ax: Axes, radii: NDArray[np.float64], curve: CurveBand, color: str, scale: float = 1.0
) -> tuple[_Label, list[_Strip]]:
    """Draw the line and its band, times ``scale``; return its label and what it covers."""
    center, low, high = (
        scale * np.asarray(v, dtype=np.float64) for v in (curve.center, curve.low, curve.high)
    )
    ax.fill_between(radii, low, high, color=color, alpha=0.2, linewidth=0)
    (line,) = ax.plot(radii, center, color=color, linewidth=1.6)
    strips = [_Strip(radii, low, high, rank=1), _Strip(radii, center, center, radius=0.8)]
    return _Label(curve.label, line, color, tuple(strips), start=0.5), strips


def line_value_figure(
    radii_ft: ArrayLike,
    curves: Sequence[CurveBand],
    *,
    e_ref: float,
    alpha: float = 0.9,
    placed_ft: float,
    at_least: bool,
) -> Figure:
    """Expected points of a four-point attempt by the line's distance, against a three.

    ``radii_ft`` holds the line's distances from the rim in feet, increasing. Each entry of
    ``curves`` is in points per attempt: 4 times the make rate just beyond a line at that
    radius. ``e_ref`` is the value of an average three in points per attempt, and the target is
    ``alpha`` (a fraction) times that. Both belong to the shooter of ``curves[0]``, and so does
    ``placed_ft``, the chosen line in feet: a vertical line there, with a marker on that curve.
    ``at_least`` says the line could be farther out than the radii reach, and the text beside
    the vertical line then says so. Without it, a line at the first radius is written "or
    closer", because no closer line was looked at.

    Labels are placed for the size and margins of the returned figure, so do not resize it or
    lay it out again. Saving it at another dpi is fine.

    The figure does not say what the bands cover, so the caption has to. Raises ``ValueError``
    for no curves, a curve whose length differs from ``radii_ft``, that holds NaN or infinite
    values or that leaves its band, and a ``placed_ft`` outside the radii.
    """
    radii = np.asarray(radii_ft, dtype=np.float64)
    if len(curves) == 0:
        raise ValueError("curves must not be empty")
    for curve in curves:
        _check_curve(radii, curve)
    if not radii[0] <= placed_ft <= radii[-1]:
        raise ValueError("placed_ft must be within radii_ft")

    fig, ax = _calibration_axes(radii)
    labels: list[_Label] = []
    strips: list[_Strip] = []
    for y, text, linestyle in (
        (e_ref, "a three", "-"),
        (alpha * e_ref, f"target: {100 * alpha:g}% of a three", "--"),
    ):
        level = np.full(len(radii), y)
        (line,) = ax.plot(radii, level, color=PALETTE["ink"], linewidth=1.2, linestyle=linestyle)
        strips.append(_Strip(radii, level, level, radius=0.6))
        labels.append(_Label(text, line, PALETTE["ink"], (strips[-1],)))
    for i, curve in enumerate(curves):
        color = PALETTE[_CURVE_COLORS[i % len(_CURVE_COLORS)]]
        label, covered = _draw_curve(ax, radii, curve, color)
        labels.append(label)
        strips += covered

    ax.set_ylabel("Expected points per four-point attempt\nfrom just beyond the line")
    _style(ax)
    _set_y_range(ax, strips)

    ink = PALETTE["ink"]
    at = np.array([placed_ft])
    value = np.interp(at, radii, curves[0].center)
    bottom, top = (np.array([y]) for y in ax.get_ylim())
    (post,) = ax.plot(
        [placed_ft, placed_ft],
        [*bottom, *top],
        color=PALETTE["muted"],
        linestyle=":",
        linewidth=1.2,
    )
    ax.plot(
        at,
        value,
        linestyle="none",
        marker="o",
        markersize=7.5,
        markerfacecolor=ink,
        markeredgecolor="white",
        zorder=3,
    )
    upright = _Strip(at, bottom, top, radius=0.6)
    strips += [upright, _Strip(at, value, value, radius=3.75)]
    where = f"{placed_ft:g} ft"
    if at_least:
        where = f"at least {where}"
    elif placed_ft == radii[0]:
        where = f"{where} or closer"
    labels.insert(0, _Label(f"four-point line: {where}", post, ink, (upright,)))
    _draw_labels(ax, labels, strips)
    return fig


def accuracy_margin_figure(
    radii_ft: ArrayLike,
    modeled: CurveBand,
    *,
    required: Mapping[str, NDArray[np.float64]],
    raw: BinTable | None = None,
) -> Figure:
    """Modeled make rate just beyond the line against the rate a four-point shot needs.

    ``radii_ft`` holds the line's distances from the rim in feet, increasing. ``modeled`` and
    every entry of ``required`` are make probabilities (0 to 1), one per radius, and are drawn
    in percent. The keys of ``required`` are the names shown on its lines. The gap between the
    modeled curve and the first entry of ``required`` is shaded where the curve is above it.

    ``raw`` adds the make rate of each bin with attempts as a hollow marker. Its bins must be
    1 ft wide: a modeled value at radius r covers r to r + 1 ft, so each bin is drawn at its
    left edge, and only if that edge is within ``radii_ft``. The open-ended last bin is left out.

    Labels are placed for the size and margins of the returned figure, so do not resize it or
    lay it out again. Saving it at another dpi is fine.

    The figure does not say what the band covers or what the shading means, so the caption has
    to. Raises ``ValueError`` for an empty ``required``, a curve or required line whose length
    differs from ``radii_ft`` or that holds NaN or infinite values, a curve that leaves its
    band, and raw bins that are not 1 ft wide.
    """
    radii = np.asarray(radii_ft, dtype=np.float64)
    if len(required) == 0:
        raise ValueError("required must not be empty")
    _check_curve(radii, modeled)
    _check_lengths(radii, {f"required[{name!r}]": rate for name, rate in required.items()})
    if raw is not None:
        widths = (raw.upper_ft - raw.lower_ft)[_regular(raw)]
        if np.any(np.abs(widths - 1.0) > 1e-9):
            raise ValueError("raw must have bins 1 ft wide")

    fig, ax = _calibration_axes(radii)
    center = 100 * np.asarray(modeled.center, dtype=np.float64)
    first = 100 * np.asarray(next(iter(required.values())), dtype=np.float64)
    ax.fill_between(
        radii,
        first,
        center,
        where=(center > first).tolist(),
        interpolate=True,
        color=PALETTE["sky"],
        alpha=0.2,
        linewidth=0,
    )
    strips = [_Strip(radii, first, np.maximum(center, first), rank=2)]
    labels: list[_Label] = []
    for i, (name, rate) in enumerate(required.items()):
        color_name, linestyle = _REQUIRED_STYLES[i % len(_REQUIRED_STYLES)]
        level = 100 * np.asarray(rate, dtype=np.float64)
        (line,) = ax.plot(
            radii, level, color=PALETTE[color_name], linewidth=1.2, linestyle=linestyle
        )
        strips.append(_Strip(radii, level, level, radius=0.6))
        labels.append(_Label(name, line, PALETTE[color_name], (strips[-1],)))
    label, covered = _draw_curve(ax, radii, modeled, PALETTE["blue"], scale=100.0)
    labels.append(label)
    strips += covered

    if raw is not None:
        sl = _regular(raw)
        edges = raw.lower_ft[sl]
        shown = (raw.attempts[sl] > 0) & (edges >= radii[0]) & (edges <= radii[-1])
        if shown.any():
            ink = PALETTE["ink"]
            x, y = edges[shown], 100 * raw.raw_rate[sl][shown]
            (hollow,) = ax.plot(
                x,
                y,
                linestyle="none",
                marker="o",
                markersize=4.5,
                markerfacecolor="white",
                markeredgecolor=ink,
                zorder=3,
                clip_on=False,  # a 0% or 100% bin sits on the edge of the plot
            )
            dots = [
                _Strip(np.array([a]), np.array([b]), np.array([b]), radius=2.75)
                for a, b in zip(x, y, strict=True)
            ]
            strips += dots
            labels.append(_Label("shots players chose", hollow, ink, tuple(dots), start=0.5))

    ax.set_ylabel("Make rate just beyond the line (% of shots made)")
    _style(ax)
    _set_y_range(ax, strips, cap=100.0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    _draw_labels(ax, labels, strips)
    return fig


# The two late-game figures. They are 6 in wide, so their text stays readable on a phone.

_MARGINS = np.arange(-8, 9)  # the offense's lead in points, one cell each
_Z_95 = 1.959963984540054  # 97.5th percentile of the standard normal distribution
_DOT_PT = 5.0
# Color, marker, and the marker's size in points on the solid and on the dashed curve. Blue, green
# and vermillion are close in grayscale, where the shapes tell them apart. An X closes up into a
# square when it is small.
_GAIN_STYLES = (
    ("blue", "o", _DOT_PT, 3.5),
    ("vermillion", "s", _DOT_PT, 3.5),
    ("green", "^", _DOT_PT, 3.5),
    ("ink", "X", 8.0, 8.0),
)


def _wilson_interval(
    share: NDArray[np.float64], n: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Low and high ends of the 95% Wilson interval for ``share``, as probabilities.

    ``share`` is the part of ``n`` independent trials that succeeded, from 0 to 1, with ``n``
    above 0.
    """
    z2 = _Z_95**2
    middle = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z_95 * np.sqrt(share * (1 - share) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    # The interval always holds the share; clipping keeps that true after rounding.
    return np.clip(middle - half, 0.0, share), np.clip(middle + half, share, 1.0)


def _check_cells(test: CellTest) -> None:
    n_bins = len(TIME_BINS_S)
    shape = (n_bins * len(_MARGINS),)
    for name in ("margin", "time_bin", "n", "predicted", "actual"):
        if np.shape(getattr(test, name)) != shape:
            raise ValueError(f"test.{name} must be a 1-D array of {shape[0]} cells")
    if not np.array_equal(test.time_bin, np.repeat(np.arange(n_bins), len(_MARGINS))):
        raise ValueError("test.time_bin must hold the time bins in order, 17 cells each")
    if not np.array_equal(test.margin, np.tile(_MARGINS, n_bins)):
        raise ValueError("test.margin must run from -8 to 8 in each time bin")
    if np.any(test.n < 0):
        raise ValueError("test.n must not be negative")
    for name in ("predicted", "actual"):
        p = getattr(test, name)[test.n > 0]
        if not np.all((p >= 0) & (p <= 1)):
            raise ValueError(
                f"test.{name} must hold probabilities (0 to 1) where test.n is above 0"
            )


def solver_check_figure(test: CellTest) -> Figure:
    """The solver's win chance against the share of real possessions whose offense won.

    One panel per time bin of ``test``, with the offense's lead in points along the bottom and
    win chance in percent on one shared axis. The line is ``test.predicted`` and breaks where a
    cell has no possessions; a cell between two such cells gets a short stroke. The dots are
    ``test.actual`` and leave empty cells out. Both are probabilities in ``test`` and are drawn
    in percent.

    The bars are 95% Wilson intervals for each share. They treat possessions as independent.
    Possessions of one game share a winner, so the bars are somewhat too short, and the caption
    has to say so. The figure does not say whether the solver passed, so the caption has to do
    that too.

    Raises ``ValueError``, naming the field, for cells that are not the 51 of :class:`CellTest` in
    its order, a negative count, and a predicted or actual value that is not a probability in a
    cell with possessions.
    """
    _check_cells(test)
    fig = _new_figure(figsize=(6.0, 3.8))
    fig.subplots_adjust(left=0.12, right=0.985, top=0.83, bottom=0.135, wspace=0.1)
    axes = fig.subplots(1, len(TIME_BINS_S), sharex=True, sharey=True)
    blue, ink = PALETTE["blue"], PALETTE["ink"]
    for i, (ax, (first_s, last_s)) in enumerate(zip(axes, TIME_BINS_S, strict=True)):
        cell = test.time_bin == i
        n, has = test.n[cell].astype(np.float64), test.n[cell] > 0
        solver = np.where(has, 100 * test.predicted[cell], np.nan)
        # Values at 0% and 100% sit on the edge of the plot, so nothing is clipped there.
        (line,) = ax.plot(_MARGINS, solver, color=blue, linewidth=1.6, clip_on=False)
        beside = np.concatenate([[False], has, [False]])
        alone = has & ~beside[:-2] & ~beside[2:]  # a line needs two neighbors to show
        ax.plot(
            _MARGINS[alone],
            solver[alone],
            color=blue,
            linestyle="none",
            marker="_",
            markersize=8.0,
            markeredgewidth=1.6,
            clip_on=False,
        )
        share = test.actual[cell][has]
        low, high = _wilson_interval(share, n[has])
        games = ax.errorbar(
            _MARGINS[has],
            100 * share,
            yerr=100 * np.vstack([share - low, high - share]),
            color=ink,
            linestyle="none",
            elinewidth=1.1,
            marker="o",
            markersize=_DOT_PT,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=3,
            clip_on=False,
        )
        ax.set_title(f"{first_s} to {last_s} s left", fontsize=_FONT)
        _style(ax)
    axes[0].set_xlim(-8.6, 8.6)
    axes[0].set_xticks([-8, -4, 0, 4, 8])
    axes[0].set_ylim(0, 100)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    axes[0].set_ylabel("win chance (%)")
    axes[1].set_xlabel("offense's lead at the start of the possession (points)")
    fig.legend(
        [line, games],
        ["solver", "real games, with 95% intervals"],
        loc="upper center",
        ncols=2,
        frameon=False,
        fontsize=_FONT,
    )
    return fig


def _signed(value: float, _: object = None) -> str:
    """Tick label with a plus or minus sign, and none on zero."""
    if abs(value) < 1e-9:
        return "0"
    return f"{value:+g}".replace("-", "\u2212")


def comeback_gain_figure(
    deficit: ArrayLike,
    gains: Mapping[int, CurveBand],
    *,
    also: Mapping[int, ArrayLike] | None = None,
) -> Figure:
    """Change in the offense's win chance by how far it trails, one curve per time left.

    ``deficit`` holds whole points behind, increasing, from 1. The keys of ``gains`` are seconds
    left, and each curve is named by its key ("24 s left"); :attr:`CurveBand.label` is not shown.
    Curves and bands are in percentage points of win chance, one entry per deficit, and are drawn
    in the order of the keys with a marker at every deficit. There is room for four curves at most.

    ``also`` holds the same change, in percentage points, when any defense may foul, under the
    same keys: one dashed curve each with hollow markers, in the color of its solid one, and one
    legend entry for all of them. Keys of ``gains`` may be missing from it.

    Labels are placed for the size and margins of the returned figure, so do not resize it or
    lay it out again. Saving it at another dpi is fine.

    A band may miss its curve, and both are drawn as given. A percentile interval over resamples
    need not hold the full-data value, above all where most resamples tune to another pair of look
    rates than the full data does.

    The figure does not say what the bands cover or which change it shows, so the caption has to.
    Raises ``ValueError`` for deficits that are not increasing whole numbers from 1, no curves or
    more than four, a key of ``also`` that ``gains`` lacks, a curve or band whose length differs
    from ``deficit`` or that holds NaN or infinite values, and a band with ``low`` above ``high``.
    """
    x = np.asarray(deficit, dtype=np.float64)
    _check_lengths(x, {}, "deficit")
    if x[0] < 1 or not np.all(np.isfinite(x) & (x == np.round(x))):
        raise ValueError("deficit must hold whole points behind, 1 or more")
    if not 1 <= len(gains) <= len(_GAIN_STYLES):
        raise ValueError(f"gains must hold 1 to {len(_GAIN_STYLES)} curves")
    for seconds, curve in gains.items():
        _check_curve(x, replace(curve, label=f"gains[{seconds}]"), "deficit", may_miss=True)
    dashed = {} if also is None else also
    _check_lengths(x, {f"also[{seconds}]": v for seconds, v in dashed.items()}, "deficit")
    unknown = [seconds for seconds in dashed if seconds not in gains]
    if unknown:
        raise ValueError(f"also has keys that gains lacks: {unknown}")

    fig = _new_figure(figsize=(6.0, 4.2))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.975, bottom=0.12)
    margin = 0.025 * (x[-1] - x[0])  # room for a marker at either end
    ends = np.array([x[0] - margin, x[-1] + margin])
    ax.set_xlim(*ends)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    ax.set_xlabel("offense's deficit (points)")
    ax.set_ylabel("change in win chance (percentage points)")

    ax.plot(ends, np.zeros(2), color=PALETTE["muted"], linewidth=1.0)
    strips = [_Strip(ends, np.zeros(2), np.zeros(2), radius=0.5)]
    labels: list[_Label] = []
    lines: dict[int, list[_Strip]] = {}  # what each key draws, besides its band
    for (seconds, curve), style in zip(gains.items(), _GAIN_STYLES, strict=False):
        color_name, marker, solid_pt, hollow_pt = style
        color = PALETTE[color_name]
        label, (band, line) = _draw_curve(ax, x, replace(curve, label=f"{seconds} s left"), color)
        label.handle.set(
            marker=marker, markersize=solid_pt, markeredgecolor="white", markeredgewidth=0.6
        )
        line = replace(line, radius=solid_pt / 2 + 0.3)
        # Name each curve near its largest change, where it tends to be apart from the others.
        largest = x[np.argmax(np.abs(line.low))]
        start = float((largest - x[0]) / (x[-1] - x[0]))
        labels.append(replace(label, beside=(band, line), start=start))
        strips += [band, line]
        lines[seconds] = [line]
        if seconds in dashed:
            y = np.asarray(dashed[seconds], dtype=np.float64)
            ax.plot(
                x,
                y,
                color=color,
                linewidth=1.2,
                linestyle="--",
                marker=marker,
                markersize=hollow_pt,
                markerfacecolor="white",
                markeredgewidth=0.9,
            )
            lines[seconds].append(_Strip(x, y, y, radius=hollow_pt / 2 + 0.45))
            strips.append(lines[seconds][-1])
    labels = [
        replace(label, rivals=tuple(s for other in lines if other != seconds for s in lines[other]))
        for seconds, label in zip(lines, labels, strict=True)
    ]

    _style(ax)
    low = min(float(np.min(s.low)) for s in strips)
    high = max(float(np.max(s.high)) for s in strips)
    pad = max(0.05 * (high - low), 0.25)  # a flat result stays flat
    ax.set_ylim(low - pad, high + pad)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(_signed)
    # In a color that no curve has, since it stands for the dashes of all of them.
    fouls = Line2D(
        [], [], color=PALETTE["muted"], linewidth=1.4, linestyle="--", label="any defense may foul"
    )
    _draw_labels(ax, labels, strips, [fouls] if dashed else [])
    return fig
