"""Figures for the first three blog charts. Requires the ``plot`` extra (matplotlib).

Every function returns a ``Figure`` and leaves the backend and closing to the caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from numpy.typing import ArrayLike, NDArray

from hoopopt.geometry import Court, arc_points, three_point_line_points
from hoopopt.rules import RuleSet
from hoopopt.shots.binned import BinTable
from hoopopt.shots.selection import ConcentrationTable, top_share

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
