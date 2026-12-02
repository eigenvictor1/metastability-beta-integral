"""Standalone two-loop contour of the lowest Higgs quartic."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import (
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    MultipleLocator,
    NullFormatter,
    NullLocator,
)

from ..batch_runner import EXPECTED_ERRORS, _header, _report
from ..config import RunSpec
from ..paths import short
from ..pipeline import betas_text, build_runners, compute_steps, compute_systems, fixed_text
from ..running.curves import Curve
from ..running.scan import resolve_params, run_quartic_contour
from ..running.traces import YukawaTraces
from ..settings import PLOT_DPI
from ..theory.model import Model, namer_latex_symbol
from .gauge import MODEL_COLOURS, RUNNING_PLOT_RC, TABLE2_LEPTONS, TABLE2_QUARKS, _label_gauge_curves
from .plots import INK, MU_I_LABEL, SEQ, SERIES, _style, namer_parameter_label, plt

log = logging.getLogger(__name__)


# Drawn at the size it is printed in met-draft (0.7\\textwidth = 11.1 cm), so these are true
# point sizes next to the 11pt text: the figure must be included at its natural width.
DRAFT_WIDTH = 0.7 * 15.8 / 2.54    # inches
FS_TITLE = 10
FS_AXIS = 9                        # axis names and legend titles
FS_LABEL = 9                       # model names on the lines
FS_LEGEND = 8
FS_TICK = 8
LINE_WIDTH = 1.2
BAND_WIDTH = 5.0                   # the log10 μ_I band under each line (pt)
BAND_ALPHA = 0.55


@dataclass
class _Contour:
    model: Model
    curves: list[Curve]
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    y_label: str | None = None  # the model file's "y_label" (None: plain y)


def plot_stability(spec: RunSpec, path: str | Path, *, level: float = -0.08) -> list[Curve]:
    """Draw the contour for one theory and return its connected curves.

    The spec must scan M and one Yukawa parameter or link. Each returned curve has
    M in GeV, y in the new-Yukawa trace norm, and aux = log10(mu_* / GeV).
    """
    contour = _compute_contour(replace(spec, loops=2, betas="native"), level)
    _draw_contours([contour], Path(path), level)
    return contour.curves


def write_stability_study(specs: list[RunSpec], path: Path, *, level: float = -0.08) -> int:
    """Write one figure for the selected models and return the number of failed models."""
    specs = [replace(spec, loops=2, betas="native") for spec in specs]
    log.debug("results folder: %s", short(path.parent))
    for line in dict.fromkeys(betas_text(spec) for spec in specs):
        log.debug("%s", line)
    log.debug("stability contour: lambda(mu_*) = %g", level)

    contours = []
    for i, spec in enumerate(specs, 1):
        started = time.monotonic()
        model = spec.model
        label = model.namer_label()
        _header(i, len(specs), label)
        row: dict = {"index": i, "label": label}
        try:
            log.info("Yukawa couplings: %s", "; ".join(model.yukawa_invariants()))
            for line in fixed_text(model):
                log.debug("%s", line)
            contour = _compute_contour(spec, level)
        except EXPECTED_ERRORS as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        else:
            contours.append(contour)
            if not contour.curves:
                log.debug("no contour resolved in the scan range")
        row["time_s"] = time.monotonic() - started
        _report(row, len(specs))

    n_failed = len(specs) - len(contours)
    if contours:
        _draw_contours(contours, path, level)
        log.info("done: %d ok, %d failed -> %s", len(contours), n_failed, short(path))
    else:
        log.info("done: 0 ok, %d failed", n_failed)
    return n_failed


def _compute_contour(spec: RunSpec, level: float) -> _Contour:
    if not np.isfinite(level):
        raise ValueError("the quartic level must be finite")
    spec = spec.prepared()
    if len(spec.scan) != 2 or "M" not in spec.scan:
        raise ValueError("scan M and one new Yukawa coupling or link")
    yname = next(name for name in spec.scan if name != "M")
    model = spec.model
    if yname not in spec.links and yname not in model.new_yukawa_names():
        raise ValueError(f"{yname!r} is not a new Yukawa coupling or link")
    model.check_fixed()

    masses = np.unique(np.asarray(spec.scan["M"], dtype=float))
    yukawas = np.unique(np.asarray(spec.scan[yname], dtype=float))
    if (masses.size < 2 or not np.isfinite(masses).all() or masses[0] < spec.inputs.Mt
            or not np.isfinite(spec.numerics.mu_max) or masses[-1] >= spec.numerics.mu_max):
        raise ValueError("use at least two distinct masses with M_t <= M < numerics.mu_max")
    if not np.isfinite(yukawas).all() or np.any(yukawas < 0):
        raise ValueError("the Yukawa grid must be finite and nonnegative")
    yukawas = yukawas[yukawas > 0]  # continuation takes place in log M, log y
    if yukawas.size < 2:
        raise ValueError("use at least two distinct positive Yukawa values")
    if spec.workers is not None and spec.workers < 1:
        raise ValueError("workers must be positive or None")

    traces = YukawaTraces(model)

    def trace_norm(y: float) -> float:
        params, _ = resolve_params({**spec.fixed, yname: y}, spec.links, spec.M)
        return traces(params)[1] ** 0.25

    y_limits = np.array([trace_norm(y) for y in yukawas])
    if (not np.isfinite(y_limits).all() or np.any(y_limits <= 0)
            or np.any(np.diff(y_limits) <= 0)):
        raise ValueError("the new-Yukawa trace norm must be positive and increasing on the scan grid")

    systems, sm, _ = compute_systems(model, spec.betas, spec.loops)
    steps = compute_steps(model, systems, spec.loops)
    runners, _ = build_runners(spec, systems, sm, steps)
    curves = run_quartic_contour(runners["native"], masses, yukawas, yname, spec.fixed,
                                 spec.links, spec.inputs, level, spec.workers, label=model.namer_label())
    curves = [replace(curve, y=np.array([trace_norm(y) for y in curve.y])) for curve in curves]
    return _Contour(model, curves, (float(masses[0]), float(masses[-1])),
                    (float(y_limits[0]), float(y_limits[-1])), spec.y_label)


def _draw_contours(contours: list[_Contour], path: Path, level: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid_x = min(c.xlim[0] for c in contours), max(c.xlim[1] for c in contours)
    grid_y = min(c.ylim[0] for c in contours), max(c.ylim[1] for c in contours)
    xlim, ylim = _content_limits(contours, grid_x, grid_y)
    combined = len(contours) > 1
    heading = rf"Metastability boundary $\lambda(\mu_*) = {level:g}$"
    with plt.rc_context(RUNNING_PLOT_RC):
        fig, ax = plt.subplots(figsize=(DRAFT_WIDTH, DRAFT_WIDTH), layout="constrained")
        try:
            ax.set_box_aspect(1)
            ax.set(xscale="log", yscale="log", xlim=xlim, ylim=ylim)
            _log_ticks(ax.xaxis, *xlim, namer_scientific_tick)
            _log_ticks(ax.yaxis, *ylim, lambda value, _: f"{value:g}")
            ax.set_xlabel(namer_parameter_label("M"), color=INK, fontsize=FS_AXIS)
            y_label = next((c.y_label for c in contours if c.y_label), None)
            ax.set_ylabel(y_label or r"$y$", color=INK, fontsize=FS_AXIS)
            _style(ax)
            ax.tick_params(labelsize=FS_TICK)
            norm = _mu_I_norm(contours)
            labelled = []                     # (model name, its longest line, all its lines)
            for i, contour in enumerate(contours):
                name = contour.model.namer_label()
                colour = MODEL_COLOURS.get(name, SERIES[i % len(SERIES)])
                x0, x1 = contour.xlim
                y0, y1 = contour.ylim
                # The tracer may extend slightly past its own grid limits.
                clip = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData)
                lines = []
                for curve in contour.curves:
                    # Dashed where the lowest λ is where the running ended (no minimum before it).
                    for piece, at_end in _pieces(curve):
                        line, = ax.plot(curve.M[piece], curve.y[piece], label=name, color=colour,
                                        lw=LINE_WIDTH, ls=(0, (4, 2)) if at_end else "-", zorder=4)
                        line.set_clip_path(clip)
                        lines.append(line)
                    if norm is not None:
                        _mu_I_band(ax, curve, norm, clip)
                if lines:
                    labelled.append((name, max(lines, key=lambda line: len(line.get_xdata())), lines))
            title_style = {"color": INK, "fontsize": FS_TITLE, "fontfamily": "DejaVu Serif", "fontweight": "bold"}
            if norm is not None:
                bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=ax,
                                   location="right", fraction=0.04, pad=0.02, aspect=35)
                bar.locator = MultipleLocator(1)
                bar.update_ticks()
                bar.solids.set_alpha(BAND_ALPHA)
                bar.set_label(MU_I_LABEL, color=INK, fontsize=FS_AXIS)
                bar.ax.tick_params(colors=INK, labelsize=FS_TICK)
                bar.outline.set_linewidth(0.6)
            if not ax.lines:
                ax.text(0.5, 0.5, "No contour resolved", ha="center",
                        va="center", transform=ax.transAxes, color=INK, fontsize=FS_TICK)
            if combined:
                _group_header(fig, ax, contours, heading, title_style)
            else:
                ax.set_title(heading, loc="left", **title_style)
                fig.canvas.draw()
            _label_lines(ax, labelled)
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.08)
        finally:
            plt.close(fig)


def _mu_I_norm(contours: list[_Contour]):
    """Colour scale of log10 μ_I over all the curves, widened to whole decades; None without μ_I."""
    values = [np.log10(c.mu_I[np.isfinite(c.mu_I) & (c.mu_I > 0)])
              for contour in contours for c in contour.curves if c.mu_I is not None]
    values = np.concatenate(values) if values else np.empty(0)
    if values.size == 0:
        return None
    lo, hi = np.floor(values.min()), np.ceil(values.max())
    return matplotlib.colors.Normalize(lo, hi if hi > lo else lo + 1)


def _mu_I_band(ax, curve: Curve, norm, clip) -> None:
    """A wide semi-transparent band under the curve, coloured by log10 μ_I along it (as the
    bands under the curves of the trace plots)."""
    mu = np.asarray(curve.mu_I, float)
    good = np.isfinite(mu) & (mu > 0)
    points = np.column_stack((curve.M, curve.y))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    keep = good[:-1] & good[1:]
    if not keep.any():
        return
    value = 0.5 * (np.log10(np.where(good, mu, 1)[:-1]) + np.log10(np.where(good, mu, 1)[1:]))
    band = LineCollection(segments[keep], cmap=SEQ, norm=norm, linewidths=BAND_WIDTH,
                          alpha=BAND_ALPHA, capstyle="butt", joinstyle="round", zorder=3)
    band.set_array(value[keep])
    band.set_clip_path(clip)
    ax.add_collection(band, autolim=False)


def _pieces(curve: Curve) -> list[tuple[slice, bool]]:
    """The stretches of a curve with the same at_end flag, as (index slice, at_end). Each one
    runs on to the first point of the next, so the drawn line has no gap; a one-point stretch
    at the very end is left to the segment before it."""
    n = len(curve.M)
    flags = np.zeros(n, bool) if curve.at_end is None else np.asarray(curve.at_end, bool)
    starts = np.r_[0, np.flatnonzero(flags[1:] != flags[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    return [(slice(a, min(b + 1, n)), bool(flags[a])) for a, b in zip(starts, ends)
            if min(b + 1, n) - a >= 2]


def _label_lines(ax, labelled: list[tuple[str, object, list]]) -> None:
    """Model names inside the axes, in the colour of their lines, with arrows to them: the
    labelling of the gauge-running plots (gauge._label_gauge_curves). Each model is labelled
    once, on its longest curve; all of its curves are obstacles for the labels."""
    if not labelled:
        return
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lines, keys, arrays, paths = [], [], [], {}
    for name, longest, all_lines in labelled:
        for line in all_lines:
            x, y = map(np.asarray, line.get_data())
            keep = np.isfinite(x) & np.isfinite(y) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            x, y = x[keep], y[keep]
            if len(x) < 2:
                continue
            order = np.argsort(x)
            x, y = x[order], y[order]
            points = np.column_stack((x, y))
            paths.setdefault(name, []).append(np.stack((points[:-1], points[1:]), axis=1))
            if line is longest:
                lines.append(line)
                keys.append(name)
                arrays.append((x, y))
    _label_gauge_curves(ax, lines, keys, arrays, paths, size=FS_LABEL)


def _content_limits(contours: list[_Contour], grid_x: tuple[float, float],
                    grid_y: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Log-axis limits around the drawn curves: their bounding box inside the scan grid, widened
    by a margin of 6% of its log span on each side (at least a factor 1.15 in M and 1.05 in y,
    so a flat line is not glued to the frame) and kept inside the grid. Without curves, the grid."""
    xs, ys = [], []
    for c in contours:
        for curve in c.curves:
            M, y = np.asarray(curve.M, float), np.asarray(curve.y, float)
            ok = (np.isfinite(M) & np.isfinite(y) & (M > 0) & (y > 0)
                  & (M >= c.xlim[0]) & (M <= c.xlim[1]) & (y >= c.ylim[0]) & (y <= c.ylim[1]))
            xs.append(M[ok])
            ys.append(y[ok])
    xs = np.concatenate(xs) if xs else np.empty(0)
    ys = np.concatenate(ys) if ys else np.empty(0)
    if xs.size == 0:
        return grid_x, grid_y

    def around(v: np.ndarray, grid: tuple[float, float], min_pad: float) -> tuple[float, float]:
        lo, hi = np.log10(v.min()), np.log10(v.max())
        pad = max(0.06 * (hi - lo), np.log10(min_pad))
        return (max(10 ** (lo - pad), grid[0]), min(10 ** (hi + pad), grid[1]))

    return around(xs, grid_x, 1.15), around(ys, grid_y, 1.05)


def _log_ticks(axis, lo: float, hi: float, fmt) -> None:
    """Major ticks on a log axis that stay readable on any range: decades only when the range
    spans more than two decades, 1-2-5 per decade down to one decade, 1-9 below that."""
    decades = np.log10(hi / lo)
    if decades > 2:
        axis.set_major_locator(LogLocator(numticks=8))
        axis.set_major_formatter(LogFormatterMathtext())
        axis.set_minor_locator(LogLocator(subs=np.arange(2, 10), numticks=100))
        axis.set_minor_formatter(NullFormatter())
        return
    subs = (1, 2, 5) if decades > 0.7 else tuple(range(1, 10))
    axis.set_major_locator(LogLocator(subs=subs, numticks=100))
    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_locator(NullLocator())


def namer_scientific_tick(value: float, _=None) -> str:
    """A mass tick as a power of ten, or as a×10^b when it is not one."""
    if value <= 0:
        return ""
    b = int(np.floor(np.log10(value) + 1e-9))
    a = value / 10 ** b
    if abs(a - round(a)) < 1e-6:
        a = round(a)
    return rf"$10^{{{b}}}$" if a == 1 else rf"${a:g}\times10^{{{b}}}$"


def _group_header(fig, ax, contours: list[_Contour], heading: str, title_style: dict) -> None:
    """The header of the gauge-running figures (see output/gauge.py): the models in an "Exotic
    leptons" and an "Exotic quarks" legend, each in Table 2 order on two rows, right-aligned
    above the axes, and the title just above the axes. The figure grows by the header height
    (and in width when the header is wider than the space left of the axes' right edge)."""
    by_label = {}
    for line in ax.lines:
        by_label.setdefault(line.get_label(), line)
    leptons, quarks = [], []
    for c in contours:
        name = c.model.namer_label()
        if name not in by_label:
            continue
        coloured = (name in TABLE2_QUARKS if name in (*TABLE2_LEPTONS, *TABLE2_QUARKS)
                    else any(f.su3 != (0, 0) for f in c.model.new_fields))
        (quarks if coloured else leptons).append(name)
    leptons.sort(key=lambda name: TABLE2_LEPTONS.index(name) if name in TABLE2_LEPTONS else len(TABLE2_LEPTONS))
    quarks.sort(key=lambda name: TABLE2_QUARKS.index(name) if name in TABLE2_QUARKS else len(TABLE2_QUARKS))
    common = {"fontsize": FS_LEGEND, "frameon": False, "labelcolor": INK, "handlelength": 1.875,
              "borderaxespad": 0}
    group_legends = []
    for title, members in (("Exotic leptons", leptons), ("Exotic quarks", quarks)):
        if not members:
            continue
        columns = (len(members) + 1) // 2
        rows = (len(members) + columns - 1) // columns
        padded = members + [None] * (rows * columns - len(members))
        # Matplotlib fills columns first; reorder to display Table 2 row by row.
        ordered = [padded[row * columns + column] for column in range(columns) for row in range(rows)]
        handles = [Line2D([], [], color=by_label[m].get_color(), lw=by_label[m].get_linewidth())
                   if m else Line2D([], [], color="none") for m in ordered]
        labels = [f"${namer_latex_symbol(m)}$" if m else "" for m in ordered]
        group_legends.append(fig.legend(handles, labels, ncol=columns, columnspacing=1.8,
                                        title=title, title_fontsize=FS_AXIS, alignment="left",
                                        loc="upper left", bbox_to_anchor=(0, 1), **common))
    title = fig.suptitle(heading, x=0.04, y=0.98, ha="left", **title_style)
    if not group_legends:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sizes = [legend.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
             for legend in group_legends]
    gap = 0.35 * FS_LEGEND / 12
    content_width = sum(size.width for size in sizes) + gap * (len(sizes) - 1)
    plot_height = fig.get_figheight()
    header_height = max(size.height for size in sizes) + 0.64 * FS_TITLE / 16
    figure_height = plot_height + header_height
    figure_width = fig.get_figwidth()
    fig.set_size_inches(figure_width, figure_height)
    fig.get_layout_engine().set(rect=(0, 0, 1, plot_height / figure_height))
    fig.canvas.draw()
    # The square axes move when the figure is resized: widen until the header, right-aligned
    # with the axes, starts inside the figure.
    for _ in range(4):
        overflow = content_width + 0.05 - ax.get_position().x1 * figure_width
        if overflow <= 0:
            break
        figure_width += overflow
        fig.set_size_inches(figure_width, figure_height)
        fig.canvas.draw()
    title.set_x(ax.get_position().x0)
    title.set_y(ax.get_position().y1 + 0.30 * FS_TITLE / 16 / figure_height)
    left = ax.get_position().x1 - content_width / figure_width
    top = 1 - 0.34 * FS_TITLE / 16 / figure_height
    for legend, size in zip(group_legends, sizes):
        legend.set_bbox_to_anchor((left, top))
        left += (size.width + gap) / figure_width
    fig.canvas.draw()
