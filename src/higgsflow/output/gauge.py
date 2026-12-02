"""Two-loop coupling curves and optional Yukawa-scan bands for every model."""
from __future__ import annotations

import csv
import logging
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, NullLocator
from matplotlib.transforms import Bbox

from ..config import Study
from ..paths import results_root, short
from ..running.gauge import GAUGE, GaugeRunning, gauge_coefficients, one_loop_gauge_running
from ..running.gauge_band import GaugeBand, two_loop_gauge_running
from ..settings import PLOT_DPI
from ..theory import couplings as cp
from ..theory.model import namer_latex_symbol
from .layout import backup_files, write_json
from .plots import INK, INK2, _style

log = logging.getLogger(__name__)

# Multiplet order in the manuscript's Table 2 (tab:yuk-sm).
TABLE2_LEPTONS = ("N", "Sigma", "E", "Delta1", "Delta3", "Sigma1")
TABLE2_QUARKS = ("U", "D", "Q1", "Q7", "Q5", "T1", "T2")

# Cool leptons and warm quarks; related SU(2) multiplets share a hue.
MODEL_COLOURS = {
    "N": "#2463a8", "E": "#568ac4",
    "Sigma": "#087d7a", "Sigma1": "#49a49b",
    "Delta1": "#5b50a3", "Delta3": "#8c73bd",
    "U": "#c43b32", "D": "#e16a55",
    "Q1": "#cf6c12", "Q7": "#e89028", "Q5": "#a74c0d",
    "T1": "#9a7612", "T2": "#c4a33b",
}
RUNNING_PLOT_RC = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                   "axes.formatter.use_mathtext": True}


def plot_gauge_running(run: GaugeRunning, title: str, band: GaugeBand | None = None):
    """Single-model wrapper for the shared three-panel gauge figure."""
    return plot_gauge_models([(title, run, band)], title)


def plot_gauge_models(models: list[tuple[str, GaugeRunning, GaugeBand | None]], title: str,
                      *, include_matter: bool = False, reference_y: float = 0.0):
    """Gauge panels, optionally followed by quartic, top and new-Yukawa panels."""
    if not models:
        raise ValueError("at least one model is required for a gauge plot")
    if include_matter and any(band is None or cp.QUARTIC not in band.curves
                              or cp.TOP_YUKAWA not in band.curves for _, _, band in models):
        raise ValueError("matter panels require full two-loop coupled trajectories")
    leptons, quarks = [], []
    for label, run, _ in models:
        coloured = bool(run.overlap_keys.get("g3", (None, None, ()))[2])
        (quarks if coloured else leptons).append(label)
    leptons.sort(key=lambda label: TABLE2_LEPTONS.index(label) if label in TABLE2_LEPTONS else len(TABLE2_LEPTONS))
    quarks.sort(key=lambda label: TABLE2_QUARKS.index(label) if label in TABLE2_QUARKS else len(TABLE2_QUARKS))
    colours = {}
    for names, palette in ((leptons, ("#2463a8", "#087d7a", "#5b50a3", "#568ac4", "#49a49b", "#8c73bd")),
                           (quarks, ("#c43b32", "#e16a55", "#cf6c12", "#e89028", "#a74c0d", "#9a7612", "#c4a33b"))):
        colours.update({name: MODEL_COLOURS.get(name, palette[i % len(palette)]) for i, name in enumerate(names)})
    plot_height = 11.0 if include_matter else 5.5
    figure_height = plot_height
    with plt.rc_context(RUNNING_PLOT_RC):
        fig, grid = plt.subplots(2 if include_matter else 1, 3, figsize=(12, figure_height),
                                sharex=True, layout="constrained", squeeze=False)
        axes = grid[0]
        plot_start = min(run.mu[0] for _, run, _ in models)
        plot_end = max(band.mu[-1] if band is not None else run.mu[-1] for _, run, band in models)
        thresholds = sorted({mass for _, run, _ in models for mass in run.thresholds})
        _, first_run, first_band = models[0]
        panels = []
        for name, ax in zip(GAUGE, axes):
            _style(ax)
            lines = []
            keys = []
            if first_band is not None:
                ax.plot(first_band.mu, first_band.sm[name], color=INK2, ls="--", lw=2, zorder=100, label="SM")
            else:
                ax.plot(first_run.mu, first_run.sm[name], color=INK2, ls="--", lw=2, zorder=100, label="SM")
            for i, (label, run, band) in enumerate(models):
                colour = colours[label]
                threshold = run.activation_mass
                if threshold is None:
                    threshold = min(run.thresholds, default=run.mu[0])
                if band is not None:
                    x = band.mu
                    active = x >= threshold * (1 - 1e-12)
                    if len(band.y) > 1:
                        ax.fill_between(x, band.lower[name], band.upper[name], where=(band.count > 0) & active,
                                        color=colour, alpha=0.25, linewidth=0, edgecolor="none", zorder=3)
                    zero = np.flatnonzero(np.isclose(band.y, reference_y, rtol=0, atol=1e-12))
                    if zero.size:
                        reference = np.where(active, band.curves[name][zero[0]], np.nan)
                        lines += ax.plot(x, reference, color=colour, lw=2, zorder=4, label=label)
                        keys.append(run.overlap_keys.get(name, ("unknown", i)))
                        finite = np.flatnonzero(np.isfinite(reference))
                        if finite.size and band.mu[finite[-1]] < band.mu[-1] * (1 - 1e-10):
                            k = finite[-1]
                            ax.plot(x[k], reference[k], "x", color=colour, ms=6, mew=1.5, zorder=4)
                else:
                    values = np.where(run.mu >= threshold * (1 - 1e-12), run.g[name], np.nan)
                    lines += ax.plot(run.mu, values, color=colour, lw=2, label=label)
                    keys.append(run.overlap_keys.get(name, ("unknown", i)))
                    if run.stop_scales:
                        ax.plot(run.mu[-1], run.g[name][-1], "x", color=colour, ms=6, mew=1.5)
            for mass in thresholds:
                ax.axvline(mass, color=INK2, ls=(0, (2, 3)), lw=0.8)
            symbol = cp.namer_coupling_label(name).strip("$")
            ax.set(xscale="log", yscale="log", xlim=(plot_start, plot_end))
            powers = np.arange(np.ceil(np.log10(plot_start)), np.floor(np.log10(plot_end)) + 1, 2)
            ticks = np.unique(np.r_[plot_start, 10.0**powers, plot_end])
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(LogFormatterMathtext())
            bottom, top = ax.get_ylim()
            sm_values = first_band.sm[name] if first_band is not None else first_run.sm[name]
            # Leave a clear lane below the SM for its mandatory lower callout.
            bottom = min(bottom, np.nanmin(sm_values) / (top / bottom)**0.22)
            ax.set_ylim(bottom, top)
            existing = np.r_[ax.yaxis.get_majorticklocs(), ax.yaxis.get_minorticklocs()]
            decades = 10.0**np.arange(np.floor(np.log10(bottom)), 0)
            below_one = (np.array([2, 4, 6, 8])[:, None] * decades).ravel()
            y_ticks = np.unique(np.r_[below_one, existing[existing >= 1]])
            ax.set_yticks(y_ticks[(y_ticks >= bottom) & (y_ticks <= top)])
            ax.yaxis.set_minor_locator(NullLocator())
            decimal = FuncFormatter(lambda value, position: f"{value:.12f}".rstrip("0").rstrip("."))
            ax.yaxis.set_major_formatter(decimal)
            ax.tick_params(labelsize=12)
            if not include_matter:
                ax.set_xlabel(r"$\mu$ [GeV]", color=INK, fontsize=14)
            ax.set_ylabel(rf"${symbol}(\mu)$", color=INK, fontsize=14)
            panels.append((ax, lines, keys))
            for line in ax.lines:
                line.set_alpha(1)
        matter_panels = (_plot_matter_panels(grid[1], models, colours, thresholds,
                                           plot_start, plot_end, reference_y) if include_matter else [])
        handles, labels = axes[0].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        common = {"fontsize": 12, "frameon": False, "labelcolor": INK, "handlelength": 1.875,
                  "borderaxespad": 0}
        sm_legend = fig.legend([by_label["SM"]], [r"$\mathrm{SM}$"],
                               loc="center left", bbox_to_anchor=(0, 0), **common)
        groups = [("Exotic leptons", leptons), ("Exotic quarks", quarks)]
        groups = [(heading, names) for heading, names in groups if names]
        group_legends = []
        for heading, names in groups:
            columns = (len(names) + 1) // 2
            rows = (len(names) + columns - 1) // columns
            padded = names + [None] * (rows * columns - len(names))
            # Matplotlib fills columns first; reorder to display Table 2 row by row.
            ordered = [padded[row * columns + column] for column in range(columns) for row in range(rows)]
            group_handles = [by_label[label] if label else Line2D([], [], color="none") for label in ordered]
            group_labels = [f"${namer_latex_symbol(label)}$" if label else "" for label in ordered]
            group_legends.append(fig.legend(
                group_handles, group_labels, ncol=columns, columnspacing=1.8,
                title=heading, title_fontsize=13, alignment="left",
                loc="upper left", bbox_to_anchor=(0, 1), **common))
        description = ("2-loop running of the couplings" if include_matter else
                       "2-loop running of the gauge couplings"
                       if first_band is not None
                       else "1-loop running of the gauge couplings")
        heading = fig.suptitle(description, x=0.04, y=0.98, ha="left", color=INK, fontsize=16,
                              fontfamily="DejaVu Serif", fontweight="bold")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legends = [sm_legend, *group_legends]
        sizes = [legend.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
                 for legend in legends]
        gap = 0.35
        content_width = sum(size.width for size in sizes) + gap * (len(legends) - 1)
        header_height = max(size.height for size in sizes) + 0.64
        figure_height = plot_height + header_height
        figure_width = fig.get_figwidth()
        fig.set_size_inches(figure_width, figure_height)
        # Give the horizontal legend its own header above all three panels.
        fig.get_layout_engine().set(rect=(0, 0, 1, plot_height / figure_height))
        fig.canvas.draw()
        heading.set_y(axes[0].get_position().y1 + 0.30 / figure_height)
        left = axes[-1].get_position().x1 - content_width / figure_width
        sm_left = left
        top = 1 - 0.34 / figure_height
        left += (sizes[0].width + gap) / figure_width
        for legend, size in zip(group_legends, sizes[1:]):
            legend.set_bbox_to_anchor((left, top))
            left += (size.width + gap) / figure_width
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Keep the SM sample vertically centred beside the two model rows.
        entries = [text.get_window_extent(renderer) for legend in group_legends
                   for text in legend.get_texts() if text.get_text()]
        middle = (min(box.y0 for box in entries) + max(box.y1 for box in entries)) / 2
        sm_legend.set_bbox_to_anchor((sm_left, middle / fig.bbox.height))
        fig.canvas.draw()
        for ax, lines, keys in panels:
            _stripe_overlaps(ax, lines, keys, thresholds)
        for ax, lines, keys in matter_panels:
            arrays, paths = [], {}
            for key, line in zip(keys, lines):
                x, y = map(np.asarray, line.get_data())
                good = np.isfinite(x) & np.isfinite(y) & (x > 0)
                x, y = x[good], y[good]
                arrays.append((x, y))
                points = np.column_stack((x, y))
                paths[key] = [np.stack((points[:-1], points[1:]), axis=1)]
            _label_gauge_curves(ax, lines, keys, arrays, paths, spread_labels=True)
    return fig


def _plot_matter_panels(axes, models, colours, thresholds, plot_start, plot_end, reference_y):
    """Use the same stopped trajectories and Yukawa scan as the gauge bands."""
    names = (cp.QUARTIC, cp.TOP_YUKAWA, "y_new")
    labels = (r"$\lambda(\mu)$", r"$y_{\rm top}(\mu)$", r"$y_{\rm new}(\mu)$")
    panels = []
    for ax, name, label in zip(axes, names, labels):
        _style(ax)
        lines, keys = [], []
        for model, run, band in models:
            colour = colours[model]
            members = ([n for n in band.curves if cp.is_new_yukawa(n)]
                       if name == "y_new" else [name])
            if not members:
                continue
            lower = np.min([band.lower[n] for n in members], axis=0)
            upper = np.max([band.upper[n] for n in members], axis=0)
            threshold = run.activation_mass or min(run.thresholds, default=plot_start)
            active = band.mu >= threshold * (1 - 1e-12)
            if len(band.y) > 1:
                ax.fill_between(band.mu, lower, upper, where=active & np.isfinite(lower),
                                color=colour, alpha=0.25, linewidth=0, zorder=3)
            zero = np.flatnonzero(np.isclose(band.y, reference_y, rtol=0, atol=1e-12))
            if zero.size:
                for member in members:
                    reference = np.where(active, band.curves[member][zero[0]], np.nan)
                    lines += ax.plot(band.mu, reference, color=colour, lw=2, zorder=4, label=model)
                    keys.append((model, member))
                    finite = np.flatnonzero(np.isfinite(reference))
                    if finite.size and band.mu[finite[-1]] < plot_end * (1 - 1e-10):
                        k = finite[-1]
                        marker, = ax.plot(band.mu[k], reference[k], "x", color=colour,
                                          ms=6, mew=1.5, zorder=5)
                        marker.set_gid(f"early-stop-{model}-{member}")
        first = models[0][2]
        if name != "y_new":
            ax.plot(first.mu, first.sm[name], color=INK2, ls="--", lw=2, zorder=100, label="SM")
        if name == cp.QUARTIC:
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_yscale("linear")
            ax.set_ylim(-0.2, 0.2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        elif all(len(band.y) == 1 for _, _, band in models):
            values = np.concatenate([np.asarray(line.get_ydata()) for line in ax.lines])
            values = values[np.isfinite(values)]
            span = max(float(np.ptp(values)), 0.1)
            ax.set_ylim(max(0, float(values.min()) - 0.15 * span), float(values.max()) + 0.2 * span)
        else:
            ax.set_ylim(-0.02, cp.PERT_GAUGE_YUKAWA * 1.03)
        for mass in thresholds:
            ax.axvline(mass, color=INK2, ls=(0, (2, 3)), lw=0.8)
        ax.set(xscale="log", xlim=(plot_start, plot_end))
        ax.set_xlabel(r"$\mu$ [GeV]", color=INK, fontsize=14)
        ax.set_ylabel(label, color=INK, fontsize=14)
        ax.tick_params(labelsize=12)
        panels.append((ax, lines, keys))
    return panels


def _stripe_overlaps(ax, lines, keys, thresholds) -> None:
    """Merge exact one-loop groups into continuous, broadly striped mean paths."""
    lo, hi = ax.get_xlim()
    knots = [lo, hi, *(mass for mass in thresholds if lo <= mass <= hi)]
    arrays = []
    for line in lines:
        x, y = map(np.asarray, line.get_data())
        valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        x, y = x[valid], y[valid]
        arrays.append((x, y))
        if x.size:
            knots += [v for v in (x[0], x[-1]) if lo <= v <= hi]
    x = np.unique(np.r_[np.geomspace(lo, hi, 2500), knots])
    values = np.array([np.interp(np.log(x), np.log(xx), yy, left=np.nan, right=np.nan)
                       if xx.size else np.full(x.shape, np.nan) for xx, yy in arrays])
    finite = np.isfinite(values[:, :-1]) & np.isfinite(values[:, 1:])
    masked = np.zeros(finite.shape, dtype=bool)
    groups = {}
    for k in range(len(x) - 1):
        pending = list(np.flatnonzero(finite[:, k]))
        while pending:
            first = pending.pop(0)
            group = [first]
            for other in pending[:]:
                if keys[first] == keys[other]:
                    group.append(other)
                    pending.remove(other)
            if len(group) > 1:
                groups.setdefault(tuple(group), []).append(k)
                masked[group, k] = True
    if not groups:
        paths = {key: [np.stack((np.column_stack((xx[:-1], yy[:-1])),
                                np.column_stack((xx[1:], yy[1:]))), axis=1)]
                 for key, (xx, yy) in zip(keys, arrays) if len(xx) > 1}
        _label_gauge_curves(ax, lines, keys, arrays, paths)
        return
    # Fix the established limits before replacing line artists with collections.
    ax.set_ylim(ax.get_ylim())
    paths = {}
    for i, line in enumerate(lines):
        visible = finite[i] & ~masked[i]
        segments = np.stack((np.column_stack((x[:-1], values[i, :-1])),
                             np.column_stack((x[1:], values[i, 1:]))), axis=1)
        if visible.any():
            paths.setdefault(keys[i], []).append(segments[visible])
            ax.add_collection(LineCollection(segments[visible], colors=[line.get_color()],
                                             linewidths=line.get_linewidth(), alpha=1,
                                             zorder=line.get_zorder()), autolim=False)
        line.set_data([], [])  # retain the original colour and name for the shared legend
    for group, indices in groups.items():
        chunks = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        for chunk in chunks:
            start, end = chunk[0], chunk[-1] + 1
            points = np.column_stack((x[start:end + 1], values[list(group), start:end + 1].mean(axis=0)))
            paths.setdefault(keys[group[0]], []).append(np.stack((points[:-1], points[1:]), axis=1))
            display = ax.transData.transform(points)
            lengths = np.linalg.norm(np.diff(display, axis=0), axis=1)
            distance = np.r_[0, np.cumsum(lengths)]
            if distance[-1] <= 0:
                continue
            stripe = min(12 * ax.figure.dpi / 72, distance[-1] / len(group))
            edges = np.r_[np.arange(0, distance[-1], stripe), distance[-1]]
            segments, colours = [], []
            for phase, (begin, finish) in enumerate(zip(edges[:-1], edges[1:])):
                endpoints = np.column_stack([np.interp([begin, finish], distance, display[:, j]) for j in (0, 1)])
                interior = display[(distance > begin) & (distance < finish)]
                segments.append(ax.transData.inverted().transform(np.vstack((endpoints[0], interior, endpoints[1]))))
                colours.append(lines[group[phase % len(group)]].get_color())
            collection = LineCollection(segments, colors=colours, linewidths=2,
                                        capstyle="butt", joinstyle="round", alpha=1, zorder=4)
            collection.set_gid("gauge-overlap-stripes")
            ax.add_collection(collection, autolim=False)
    _label_gauge_curves(ax, lines, keys, arrays, paths)


def _segments_cross(start, finish, other_starts, other_finishes):
    """Test closed display-space segments, including collinear intersections."""
    direction = np.asarray(finish) - start
    other = np.asarray(other_finishes) - other_starts
    delta = np.asarray(other_starts) - start
    determinant = direction[0] * other[..., 1] - direction[1] * other[..., 0]
    parallel = np.abs(determinant) < 1e-10
    safe = np.where(parallel, 1, determinant)
    first = (delta[..., 0] * other[..., 1] - delta[..., 1] * other[..., 0]) / safe
    second = (delta[..., 0] * direction[1] - delta[..., 1] * direction[0]) / safe
    crossing = ~parallel & (first >= 0) & (first <= 1) & (second >= 0) & (second <= 1)
    collinear = parallel & (np.abs(delta[..., 0] * direction[1] - delta[..., 1] * direction[0]) < 1e-8)
    overlap = np.all(np.maximum(np.minimum(start, finish), np.minimum(other_starts, other_finishes))
                     <= np.minimum(np.maximum(start, finish), np.maximum(other_starts, other_finishes)) + 1e-8,
                     axis=-1)
    return crossing | (collinear & overlap)


def _leader_segment(centre, target, box):
    """Return the visible straight leader, starting at the label box edge."""
    delta = target - centre
    if box.contains(*target):
        return None
    half = np.array([box.width, box.height]) / 2
    ratios = np.divide(half, np.abs(delta), out=np.full(2, np.inf), where=np.abs(delta) > 1e-12)
    start = centre + min(ratios) * delta
    return np.array([start, target])


def _leader_hits_box(leader, box):
    if box.contains(*leader[0]) or box.contains(*leader[1]):
        return True
    corners = np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]])
    return bool(_segments_cross(*leader, corners, np.roll(corners, -1, axis=0)).any())


def _segments_hit_box(starts, finishes, box):
    """Intersect whole curve segments with a box, including between samples."""
    direction = finishes - starts
    parallel = np.abs(direction) < 1e-12
    divisor = np.where(parallel, 1, direction)
    first = (box.p0 - starts) / divisor
    last = (box.p1 - starts) / divisor
    enter = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=1)
    leave = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=1)
    outside = np.any(parallel & ((starts < box.p0) | (starts > box.p1)), axis=1)
    return ~outside & (np.maximum(enter, 0) <= np.minimum(leave, 1))


def _label_gauge_curves(ax, lines, keys, arrays, paths, *, spread_labels: bool = False,
                        size: float = 14) -> None:
    """Label every model/group on one line, with noncrossing, short leaders. size: label font
    size (pt); the label offsets and the shortest leader scale with it."""
    sm = next((line for line in ax.lines if line.get_label() == "SM"), None)
    if sm is not None:
        sx, sy = map(np.asarray, sm.get_data())
        valid = np.isfinite(sx) & np.isfinite(sy) & (sx > 0)
        if ax.get_yscale() == "log":
            valid &= sy > 0
        # The SM belongs first in any group with exactly the SM one-loop key.
        sm_key = (*keys[0][:2], ()) if keys and isinstance(keys[0], tuple) and len(keys[0]) == 3 else ("SM",)
        lines, keys, arrays = [*lines, sm], [*keys, sm_key], [*arrays, (sx[valid], sy[valid])]
        sm_points = np.column_stack((sx[valid], sy[valid]))
        sm_segments = np.stack((sm_points[:-1], sm_points[1:]), axis=1)
        if sm_key not in paths:
            paths = {**paths, sm_key: [sm_segments]}
    groups = {}
    for i, (key, (x, _)) in enumerate(zip(keys, arrays)):
        if x.size:
            groups.setdefault(key, []).append(i)
    labels = []
    for key, members in groups.items():
        lo = max(arrays[i][0][0] for i in members)
        hi = min(arrays[i][0][-1] for i in members)
        if hi <= lo:
            continue
        if key not in paths:
            continue
        segments = np.concatenate(paths[key])
        display = ax.transData.transform(segments.reshape(-1, 2)).reshape(-1, 2, 2)
        target_x = np.exp(np.log(lo) + np.linspace(0.40, 0.97, 16) * np.log(hi / lo))
        targets = []
        for tx in target_x:
            dx = ax.transData.transform((tx, 1))[0]
            matching = np.flatnonzero((display[:, 0, 0] <= dx) & (display[:, 1, 0] >= dx))
            if matching.size:
                segment = display[matching[0]]
                dy = np.interp(dx, segment[:, 0], segment[:, 1])
                targets.append(ax.transData.inverted().transform((dx, dy)))
        if targets:
            labels.append({"members": members, "targets": np.array(targets)})
    if not labels:
        return
    renderer = ax.figure.canvas.get_renderer()
    curves = [np.concatenate(chunks) for chunks in paths.values()]
    if sm is not None:
        # Keep the independently drawn dashed SM curve as a placement obstacle.
        curves.append(sm_segments)
        sm_display = ax.transData.transform(sm_points)
    display = ax.transData.transform(np.concatenate(curves).reshape(-1, 2)).reshape(-1, 2, 2)
    starts, finishes = display[:, 0], display[:, 1]
    segment_min, segment_max = np.minimum(starts, finishes), np.maximum(starts, finishes)
    owners = np.concatenate([np.full(len(curve), i) for i, curve in enumerate(curves)])
    order = {name: i for i, name in enumerate(("SM", *TABLE2_LEPTONS, *TABLE2_QUARKS))}
    for label in labels:
        members = sorted(label["members"], key=lambda i: order.get(lines[i].get_label(), len(order)))
        words = []
        for j, i in enumerate(members):
            if j:
                words.append(TextArea(",", textprops={"color": INK2, "size": size}))
            symbol = r"\mathrm{SM}" if lines[i].get_label() == "SM" else namer_latex_symbol(lines[i].get_label())
            words.append(TextArea(f"${symbol}$", textprops={"color": lines[i].get_color(), "size": size}))
        text = HPacker(children=words, align="baseline", pad=0, sep=2)
        annotation = AnnotationBbox(
            text, label["targets"][0], xybox=(0.5, 0.5), xycoords="data", boxcoords=ax.transAxes,
            box_alignment=(0.5, 0.5), pad=0.15,
            bboxprops={"facecolor": (1, 1, 1, 0.55), "edgecolor": "none", "linewidth": 0},
            arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.65, "alpha": 1, "shrinkB": 0}, zorder=200)
        annotation.set_in_layout(False)
        annotation.set_gid("gauge-overlap-label-" + "-".join(lines[i].get_label() for i in members))
        ax.add_artist(annotation)
        width, height = text.get_window_extent(renderer).size + 8
        contains_sm = any(lines[i] is sm for i in members)
        candidates = []
        scale = ax.figure.dpi / 72
        offset = scale * size / 14       # label offsets, in pixels per point at size 14
        minimum_leader = 22 * offset  # leaves at least 18 pt after arrow-end shrinking
        dx = np.r_[0, -(width / 2 + np.array([12, 30, 50, 75]) * offset),
                   width / 2 + np.array([12, 30, 50, 75]) * offset]
        steps = np.array([24, 40, 60, 85, 120, 160, 210]) if spread_labels else np.array([24, 40, 60, 85])
        dy = np.r_[-(height / 2 + steps * offset), height / 2 + steps * offset]
        offsets = np.array(np.meshgrid(dx, dy)).reshape(2, -1).T
        for target in label["targets"]:
            target_display = ax.transData.transform(target)
            if not ax.bbox.contains(*target_display):
                continue
            centres = target_display + offsets
            for centre in centres:
                box = Bbox.from_bounds(*(centre - [width / 2, height / 2]), width, height)
                if not ax.bbox.contains(*box.p0) or not ax.bbox.contains(*box.p1):
                    continue
                if contains_sm:
                    above_label = sm_display[(sm_display[:, 0] >= box.x0) & (sm_display[:, 0] <= box.x1), 1]
                    ends = np.interp([box.x0, box.x1], sm_display[:, 0], sm_display[:, 1])
                    if box.y1 + 2 * scale >= min(np.r_[above_label, ends]):
                        continue
                nearby = np.all((segment_min <= box.p1) & (segment_max >= box.p0), axis=1)
                if _segments_hit_box(starts[nearby], finishes[nearby], box).any():
                    continue
                leader = _leader_segment(centre, target_display, box)
                if leader is None or np.linalg.norm(leader[1] - leader[0]) < minimum_leader:
                    continue
                # Exclude the final arrowhead from crossing counts at its own curve.
                end = leader[1] - 2 * (leader[1] - leader[0]) / np.linalg.norm(leader[1] - leader[0])
                region_min, region_max = np.minimum(leader[0], end), np.maximum(leader[0], end)
                nearby = np.all((segment_min <= region_max) & (segment_max >= region_min), axis=1)
                crossed = _segments_cross(leader[0], end, starts[nearby], finishes[nearby])
                crossings = np.unique(owners[nearby][crossed]).size
                score = (crossings, np.linalg.norm(centre - target_display))
                candidates.append((score, centre, box, leader, target))
        label.update(annotation=annotation, candidates=sorted(candidates, key=lambda item: item[0]), width=width)
        if spread_labels:
            label["boxes"] = np.array([candidate[2].extents for candidate in label["candidates"]]).reshape(-1, 4)
            label["leaders"] = np.array([candidate[3] for candidate in label["candidates"]]).reshape(-1, 2, 2)

    def compatible(candidate, placed):
        _, _, box, leader, _ = candidate
        for other in placed:
            other_box, other_leader = other[2:4]
            if (box.overlaps(other_box) or _leader_hits_box(leader, other_box)
                    or _leader_hits_box(other_leader, box)
                    or _segments_cross(*leader, other_leader[0], other_leader[1])):
                return False
            # Leave room for the actual filled arrowheads, not just centre lines.
            distances = []
            for points, segment in ((leader, other_leader), (other_leader, leader)):
                vector = segment[1] - segment[0]
                fraction = np.clip((points - segment[0]) @ vector / (vector @ vector), 0, 1)
                distances.extend(np.linalg.norm(points - segment[0] - fraction[:, None] * vector, axis=1))
            if min(distances) < 3 * ax.figure.dpi / 72:
                return False
        return True

    # Place the longest labels first; backtrack rather than permit crossing arrows.
    sequence = sorted(range(len(labels)), key=lambda i: (-labels[i]["width"], len(labels[i]["candidates"])))
    placed = {}
    attempts = 0

    def compatible_many(label, candidate):
        """The same geometric constraints, evaluated for all candidate positions at once."""
        boxes, leaders = label["boxes"], label["leaders"]
        box, leader = candidate[2:4]
        okay = ~((boxes[:, 0] <= box.x1) & (boxes[:, 2] >= box.x0)
                 & (boxes[:, 1] <= box.y1) & (boxes[:, 3] >= box.y0))
        okay &= ~_segments_hit_box(leaders[:, 0], leaders[:, 1], box)
        vector = leader[1] - leader[0]
        parallel = np.abs(vector) < 1e-12
        divisor = np.where(parallel, 1, vector)
        first = (boxes[:, :2] - leader[0]) / divisor
        last = (boxes[:, 2:] - leader[0]) / divisor
        enter = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=1)
        leave = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=1)
        outside = np.any(parallel & ((leader[0] < boxes[:, :2]) | (leader[0] > boxes[:, 2:])), axis=1)
        okay &= outside | (np.maximum(enter, 0) > np.minimum(leave, 1))
        okay &= ~_segments_cross(*leader, leaders[:, 0], leaders[:, 1])
        fraction = np.clip((leaders - leader[0]) @ vector / (vector @ vector), 0, 1)
        distance = np.linalg.norm(leaders - leader[0] - fraction[..., None] * vector, axis=2).min(axis=1)
        other_vector = leaders[:, 1] - leaders[:, 0]
        delta = leader[None, :, :] - leaders[:, :1, :]
        fraction = np.clip(np.sum(delta * other_vector[:, None, :], axis=2)
                           / np.sum(other_vector**2, axis=1)[:, None], 0, 1)
        reverse = np.linalg.norm(delta - fraction[..., None] * other_vector[:, None, :], axis=2).min(axis=1)
        return okay & (np.minimum(distance, reverse) >= 3 * ax.figure.dpi / 72)

    def place_spread(available):
        """Forward-check the most constrained label before choosing the next position."""
        nonlocal attempts
        if not available:
            return True
        i = min(available, key=lambda j: (np.count_nonzero(available[j]), -labels[j]["width"]))
        for index in np.flatnonzero(available[i]):
            attempts += 1
            if attempts > 100000:
                return False
            candidate = labels[i]["candidates"][index]
            remaining = {}
            for j, mask in available.items():
                if j == i:
                    continue
                remaining[j] = mask & compatible_many(labels[j], candidate)
                if not remaining[j].any():
                    break
            else:
                placed[i] = candidate
                if place_spread(remaining):
                    return True
                del placed[i]
        return False

    def place(position):
        nonlocal attempts
        if position == len(sequence):
            return True
        i = sequence[position]
        for candidate in labels[i]["candidates"]:
            attempts += 1
            if attempts > 100000:
                return False
            if compatible(candidate, placed.values()):
                placed[i] = candidate
                if place(position + 1):
                    return True
                del placed[i]
        return False

    success = (place_spread({i: np.ones(len(label["candidates"]), dtype=bool)
                             for i, label in enumerate(labels)}) if spread_labels else place(0))
    if not success:
        detail = {label["annotation"].get_gid(): len(label["candidates"]) for label in labels}
        raise RuntimeError(f"could not place gauge labels without crossing arrows: {ax.get_ylabel()}, {detail}")
    # Refine against all other labels, retaining the hard noncrossing constraint.
    for _ in range(2):
        for i in sequence:
            others = [candidate for j, candidate in placed.items() if j != i]
            if spread_labels:
                available = np.ones(len(labels[i]["candidates"]), dtype=bool)
                for other in others:
                    available &= compatible_many(labels[i], other)
                placed[i] = labels[i]["candidates"][np.flatnonzero(available)[0]]
            else:
                placed[i] = next(candidate for candidate in labels[i]["candidates"] if compatible(candidate, others))
    for i, (_, centre, _, _, target) in placed.items():
        labels[i]["annotation"].xy = target
        labels[i]["annotation"].xybox = ax.transAxes.inverted().transform(centre)


def write_gauge_study(study: Study, out: str | Path | None = None, *, M: float | None = None,
                      mu_min: float = 1e2, mu_max: float | None = None, n_points: int | None = None,
                      two_loop: bool = True, y_points: int = 31, y_parameter: str = "y",
                      beta_source: str = "native") -> Path:
    """Write one combined PDF/PNG, CSV data per model, and summary.json.

    M defaults to fixed.M, then run.M, then 1 TeV. The JSON's numerics and
    sm_inputs apply per model; CLI arguments override the mass and scale grid.
    The two-loop band scans y(M) in [0, sqrt(4*pi)] (31 samples by default).
    Set two_loop=False for the fast analytic one-loop plots alone.
    """
    from ..pipeline import betas_text, fixed_text
    from ..batch_runner import _header, _report

    out = Path(out) if out is not None else results_root() / study.name / "gauge-running"
    specs = study.specs()
    labels = [s.model.namer_label() for s in specs]
    if len(set(labels)) != len(labels):
        raise ValueError("gauge-running requires distinct model names/labels")
    log.debug("results folder: %s", short(out))
    if two_loop:
        for line in dict.fromkeys(betas_text(replace(s, betas=beta_source, loops=2)) for s in specs):
            log.debug("%s", line)
    else:
        log.debug("beta functions: analytic, 1-loop, continuous matching at mass thresholds")
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    plot_models = []
    for i, spec in enumerate(specs, 1):
        started = time.time()
        label = spec.model.namer_label()
        _header(i, len(specs), label)
        if two_loop:
            log.info("Yukawa couplings: %s", "; ".join(spec.model.yukawa_invariants()))
        for line in fixed_text(spec.model):
            log.debug("%s", line)
        mass = float(M if M is not None else spec.fixed.get("M", spec.M))
        upper = (mu_max if mu_max is not None
                 else float(study.entries[i - 1].get("numerics", {}).get("mu_max", 1e18)))
        run = one_loop_gauge_running(spec.model, mass, spec.inputs,
                                     upper,
                                     spec.numerics.n_points if n_points is None else n_points,
                                     mu_min=mu_min)
        band = (two_loop_gauge_running(spec, mass, mu_min=mu_min, mu_max=upper, n_points=n_points,
                                       y_points=y_points, y_parameter=y_parameter, beta_source=beta_source)
                if two_loop else None)
        stem = f"gauge-running-{label}"
        names = [f"{stem}.{ext}" for ext in ("pdf", "png", "csv")]
        names += [f"{stem}-{kind}.csv" for kind in ("two-loop", "two-loop-samples")]
        if backup_files(out, names):
            log.debug("%s: old plots moved to backup/", label)
        plot_models.append((label, run, band))
        with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["mu_GeV", *GAUGE, *(f"{g}_SM" for g in GAUGE)])
            writer.writerows(zip(run.mu, *(run.g[g] for g in GAUGE), *(run.sm[g] for g in GAUGE)))
        summary.append({"model": spec.model.namer_label(), "M_GeV": mass, "loops": 1,
                        "g1_normalisation": "SM (g1 = g')", "sm_inputs": spec.inputs.as_dict(),
                        "mu_min_GeV": float(run.mu[0]), "mu_max_GeV": run.mu_max,
                        "mu_stop_GeV": float(run.mu[-1]),
                        "status": "nonperturbative" if run.stop_scales else "complete",
                        "stopped_by": list(run.stop_scales), "thresholds_GeV": run.thresholds,
                        "b_above_all_thresholds": dict(zip(GAUGE, map(str, gauge_coefficients(spec.model)))),
                        "g_limit": run.g_limit, "stop_scales_GeV": run.stop_scales})
        if band is not None:
            _write_band(out, stem, band)
            summary[-1]["two_loop"] = {
                "loops": 2, "beta_source": band.beta_source, "threshold": band.threshold,
                "y_parameter": band.y_parameter, "y_values": band.y.tolist(),
                "envelope": "pointwise minimum and maximum of surviving sampled trajectories",
                "samples": [{"y": float(y), "params_at_M": params, "status": sample.status,
                             "mu_stop_GeV": sample.mu_stop,
                             "reached_mu_max": bool(sample.mu_stop >= run.mu_max * (1 - 1e-10))}
                            for y, params, sample in zip(band.y, band.params, band.runs)]}
        _report({"index": i, "label": label, "time_s": time.time() - started}, len(specs))
    fig = plot_gauge_models(plot_models, study.name)
    try:
        backup_files(out, ["gauge-running.pdf", "gauge-running.png"])
        for ext in ("pdf", "png"):
            fig.savefig(out / f"gauge-running.{ext}", dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.08)
    finally:
        plt.close(fig)
    if backup_files(out, ["summary.json"]):
        log.debug("old summary moved to backup/")
    write_json(out / "summary.json", summary)
    log.info("done: %d ok, 0 failed -> %s", len(specs), short(out / "summary.json"))
    return out


def _write_band(out: Path, stem: str, band: GaugeBand) -> None:
    """Save the plotted envelope and each sampled gauge trajectory separately."""
    with (out / f"{stem}-two-loop.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["mu_GeV", "active_samples", *(f"{g}_{side}" for g in GAUGE for side in ("min", "max")),
                         *(f"{g}_SM" for g in GAUGE)])
        writer.writerows(zip(band.mu, band.count,
                             *(v for g in GAUGE for v in (band.lower[g], band.upper[g])),
                             *(band.sm[g] for g in GAUGE)))
    with (out / f"{stem}-two-loop-samples.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample", band.y_parameter, "mu_GeV", *GAUGE])
        for i, y in enumerate(band.y):
            good = np.isfinite(band.curves[GAUGE[0]][i])
            writer.writerows((i, float(y), float(band.mu[k]), *(float(band.curves[g][i, k]) for g in GAUGE))
                              for k in np.flatnonzero(good))
