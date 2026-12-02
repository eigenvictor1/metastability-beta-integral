"""The result plots (PDF).

running-<theory>.pdf       λ(μ) for example parameter points (+ SM), and the other couplings.
inscale-<theory>.pdf       μ_I as a function of one or two new-physics parameters.
inscale-min-<theory>.pdf   the same, with the scale of the minimum of λ overlaid where λ has one.
inscale-trs-<theory>.pdf   μ_I over the (Tr(YY†), Tr((YY†)²)) plane at fixed M.
"""
from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
import matplotlib.tri as mtri
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as PlotPath

from ..running.curves import CUT_SHORT, Curve, meta_value
from ..running.regions import CUTOFF_REGION
from ..running.scan import SampleResult, ScanResult
from ..running.solver import GAUGE_NONPERT, RunResult
from ..running.traces import TR2, TR4, TR4R
from ..settings import MAP_GRID, PLOT_DPI
from ..sm_inputs import M_PLANCK
from ..theory import couplings as cp

log = logging.getLogger(__name__)

# TeX look: Computer Modern for text (cmr10, glyphs it lacks from DejaVu Serif) and for math
matplotlib.rcParams.update({"font.family": ["cmr10", "DejaVu Serif"],
                            "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True})
BOLD = {"fontfamily": ["cmb10", "DejaVu Serif"]}     # bold Computer Modern (for the names in the maps)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NEUTRAL = "#b9b8b2"
HATCH = "#9a9994"                                                        # hatch lines of the regions
HATCH_LW = 0.5                   # their width: sparse thin lines
REGION = tuple(0.45 * np.array(matplotlib.colors.to_rgb(NEUTRAL)) + 0.55)   # NEUTRAL at 45% on white, opaque
SEQ = matplotlib.colormaps["magma"]           # colour map of log10 μ_I (maps with "colour_map", trace plots)
MAP_ZORDER, SHADE_ZORDER, STATUS_ZORDER = -3, -2, 2.4  # status regions cover contours, below annotations
STATUS_TEXT = {"unstable": "unstable", "stable": "stable up to $M_{Pl}$",
               **{f"{g}_nonpert": f"{cp.namer_coupling_label(g)} non-perturbative" for g in cp.GAUGE},
               "nonperturbative": "non-perturbative", "failed": "integration failed"}
STATUS_MARKER = {"g1_nonpert": "v", "g2_nonpert": "s", "g3_nonpert": "D", "nonperturbative": "^", "failed": "x"}
LAMBDA_FLOOR = -0.5                           # lowest λ shown in the running plot
LINESTYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1)), (0, (1, 1))]


TRACE_LABELS = {TR2: r"$\mathrm{Tr}(YY^\dagger)$", TR4: r"$\mathrm{Tr}[(YY^\dagger)^2]$",
                TR4R: r"$\mathrm{Tr}[(YY^\dagger)^2]^{1/4}$"}
LOG_AXES = ("M", TR2, TR4, TR4R)                      # parameters drawn (and interpolated) on log scales
Limits = dict[str, tuple[float, float]]          # {axis name: (lowest, highest) value shown}


def namer_parameter_label(name: str) -> str:
    """Axis / legend label of a coupling or scan parameter."""
    if name == "M":
        return r"$M$ [GeV]"
    return TRACE_LABELS.get(name) or cp.namer_coupling_label(name)


def _style(ax) -> None:
    """Common axis style: light grid, full rectangular frame, grey ticks."""
    ax.grid(True, color=GRID, lw=0.6)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK2)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelcolor=INK)


def namer_benchmark_label(params: dict, M: float) -> str:
    """Legend text of an example run: M and the parameter values."""
    bits = [rf"$M$={M:.3g} GeV"] + [f"{namer_parameter_label(k)}={v:.3g}" for k, v in params.items() if k != "M"]
    return ", ".join(bits)


def _refine(xa: np.ndarray, ya: np.ndarray, Z: np.ndarray, logx: bool, logy: bool, n: int = MAP_GRID
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear interpolation of Z (on the scan grid) onto an n x n grid.

    NaN cells (no instability) stay NaN, so the shaded regions keep their shape.
    """
    from scipy.interpolate import RegularGridInterpolator
    tx = np.log10(xa) if logx else np.asarray(xa, float)
    ty = np.log10(ya) if logy else np.asarray(ya, float)
    fx, fy = np.linspace(tx[0], tx[-1], n), np.linspace(ty[0], ty[-1], n)
    interp = RegularGridInterpolator((tx, ty), Z, bounds_error=False, fill_value=np.nan)
    FX, FY = np.meshgrid(fx, fy, indexing="ij")
    Zf = interp(np.stack([FX, FY], axis=-1))
    return (10 ** FX if logx else FX), (10 ** FY if logy else FY), Zf


def _lg(r: RunResult) -> np.ndarray:
    """log10 of the run's μ grid (the x axis of the running plot)."""
    return np.log10(r.mu)


# --------------------------------------------------------------------------
# Running plot
# --------------------------------------------------------------------------

def plot_running(path: Path, examples: list[RunResult], sm_run: RunResult,
                 overlay: list[RunResult] | None = None, title: str | None = None) -> None:
    """examples: list of RunResult (native); overlay: optional list of RunResult (PyR@TE), same order."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.15, 1]})
    for ax in (ax1, ax2):
        _style(ax)
    _lambda_panel(ax1, examples, sm_run, overlay, title)
    _yukawa_panel(ax2, examples, sm_run)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def _lambda_panel(ax, examples: list[RunResult], sm_run: RunResult, overlay: list[RunResult] | None,
                  title: str | None) -> None:
    """λ(μ) for the SM and each example, with μ_I, minimum and status markers."""
    ax.plot(_lg(sm_run), sm_run.coupling(cp.QUARTIC), color=INK2, lw=2, label="SM")
    if sm_run.mu_I:
        ax.plot(np.log10(sm_run.mu_I), 0, "o", ms=8, mfc="white", mec=INK2, mew=2)
    if sm_run.mu_min:
        ax.plot(np.log10(sm_run.mu_min), sm_run.lam_min, "D", ms=6, mfc="white", mec=INK2, mew=1.5)
    ax.axhline(0, color=INK2, lw=0.8)
    seen = set()
    for k, r in enumerate(examples[: len(SERIES)]):
        col = SERIES[k]
        label = namer_benchmark_label(r.params, r.M) + (
            "" if r.status == "unstable" else f"  [{STATUS_TEXT[r.status]}]"
        )
        ax.plot(_lg(r), r.coupling(cp.QUARTIC), color=col, lw=2, label=label)
        ax.axvline(np.log10(r.M), color=col, lw=1, ls=(0, (2, 3)))
        seen.add(r.status)
        _end_marker(ax, r, col)
        if overlay is not None:
            o = overlay[k]
            ax.plot(_lg(o), o.coupling(cp.QUARTIC), color=INK, lw=1, ls="--")
    if overlay is not None:
        ax.plot([], [], color=INK, lw=1, ls="--", label="PyR@TE betas (dashed)")
    ax.plot([], [], "o", ms=7, color=INK2, mec="white", mew=1.5, label=r"$\lambda=0$: instability scale $\mu_I$")
    if sm_run.mu_min or any(r.mu_min for r in examples):
        ax.plot([], [], "D", ms=6, color=INK2, mec="white", mew=1.2, label=r"minimum of $\lambda$")
    for st in (*GAUGE_NONPERT, "nonperturbative", "failed"):
        if st in seen:
            ax.plot([], [], STATUS_MARKER[st], ms=8, color=INK2, mew=2, label=STATUS_TEXT[st])
    ax.set_ylabel(r"$\lambda(\mu)$", color=INK)
    # λ keeps running after μ_I and can fall far below zero before the running stops: show
    # down to LAMBDA_FLOOR at most, so that the region around λ = 0 stays readable
    lam = np.concatenate([r.coupling(cp.QUARTIC) for r in [sm_run, *examples]])
    lam = lam[np.isfinite(lam)]
    if lam.size and lam.min() < LAMBDA_FLOOR:
        top = float(lam.max())
        ax.set_ylim(LAMBDA_FLOOR, top + 0.05 * (top - LAMBDA_FLOOR))
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    ax.set_title(title or "Running of the Higgs quartic", color=INK, fontsize=11, loc="left")


def _end_marker(ax, r: RunResult, col: str) -> None:
    """Circle at μ_I (or the status marker where a non-perturbative/failed run stops) and a
    diamond at the minimum of λ, if it has one."""
    if r.mu_min:
        ax.plot(np.log10(r.mu_min), r.lam_min, "D", ms=6, color=col, mec="white", mew=1.2)
    if r.mu_I:
        ax.plot(np.log10(r.mu_I), 0, "o", ms=8, color=col, mec="white", mew=2)
    elif r.status in STATUS_MARKER:
        lam = r.coupling(cp.QUARTIC)
        ok = np.isfinite(lam)
        if ok.any():
            i = np.flatnonzero(ok)[-1]
            ax.plot(_lg(r)[i], lam[i], STATUS_MARKER[r.status], ms=9, color=col, mew=2.2)


def _yukawa_panel(ax, examples: list[RunResult], sm_run: RunResult) -> None:
    """The other couplings: colour = example, line style = coupling."""
    others = [c for c in examples[0].couplings if c not in (cp.QUARTIC, *cp.GAUGE)] if examples else []
    for k, r in enumerate(examples[: len(SERIES)]):
        for j, c in enumerate(others):
            ax.plot(_lg(r), r.coupling(c), color=SERIES[k], lw=1.6, ls=LINESTYLES[j % len(LINESTYLES)])
    for j, c in enumerate(others):
        ax.plot([], [], color=INK2, lw=1.6, ls=LINESTYLES[j % len(LINESTYLES)], label=namer_parameter_label(c))
    ax.plot(_lg(sm_run), sm_run.coupling(cp.TOP_YUKAWA), color=INK2, lw=1.2, alpha=0.7)
    ax.set_ylabel("couplings" if any(c in cp.SINGLET_NAMES for c in others) else "Yukawa couplings",
                  color=INK)
    ax.set_xlabel(r"$\log_{10}(\mu/\mathrm{GeV})$", color=INK)
    if others:
        ax.legend(fontsize=7.5, frameon=False, ncol=min(4, len(others)), loc="best")
    ax.set_xlim(np.log10(sm_run.mu[0]), np.log10(M_PLANCK))


# --------------------------------------------------------------------------
# Instability-scale plot
# --------------------------------------------------------------------------

# status shading: (status, hatch, legend label)
# status regions: (status, hatch, legend label, colour)
STABLE_GREEN = matplotlib.colors.to_rgba("#BBD09A", alpha=1.0)  # warm pastel green, opaque
CUTOFF_GREEN = "#49764C"
STABLE_KEYS = ("stable", *GAUGE_NONPERT)       # statuses with λ > 0 all the way (green regions)
STABLE_ANY = "stable or gauge_nonpert"         # field of the stable regions together
SHADED = (("stable", None, "stable", STABLE_GREEN),
          ("g1_nonpert", "|", STATUS_TEXT["g1_nonpert"], STABLE_GREEN),
          ("g2_nonpert", "\\", STATUS_TEXT["g2_nonpert"], STABLE_GREEN),
          ("g3_nonpert", "-", STATUS_TEXT["g3_nonpert"], STABLE_GREEN),
          ("nonperturbative", "/", "non-perturbative", "white"),   # white with sparse thin lines
          ("failed", "xx", "integration failed", None),
          ("unscanned", "..", "outside the scan", None))
MU_I_LABEL = r"$\log_{10}(\mu_I/\mathrm{GeV})$"
MU_MIN_LABEL = r"$\log_{10}(\mu_{\min}/\mathrm{GeV})$"   # scale of the minimum of λ
CONTOUR_LW = 0.6                              # width of the contour lines of the maps
MIN_LINE = "#6495ed"                          # μ_min contours, their labels and the minimum line: cornflower blue
MIN_DASH = (0, (8, 6))                        # μ_min contours: long dashes, wide gaps (points)
MIN_SHADE = (0.10, 0.05, 0.95)                # cornflower shading between them: opacity of the band of
                                              # highest μ_min, step per contour, cap (never opaque)
LAM_MIN_LABEL = r"$\lambda_{\min}$"            # value of λ at its minimum
META_YELLOW = matplotlib.colors.to_rgba("#FFD579", alpha=1.0)  # warm pastel yellow, opaque
UNSTABLE_RED = matplotlib.colors.to_rgba("#E99B91", alpha=1.0)  # warm pastel coral, opaque
HIDDEN_META_LEVEL = -0.06                     # omit the contour and its label
META_THIN_LW = 0.8                           # with a second line: the meta_lambda line, thin,
META_SMALL = 9                               # and its label, smaller
META_LABEL_BOX = (1.00, 1.00, 1.00, 0.55)      # semi-transparent white behind the lower-level label
META_LINE = INK                               # the line λ_min = meta_lambda, between the metastable
META_DASH = (0, (8, 3, 1.5, 3))                # and unstable regions: black, dash-dotted
META_LINE_LW = 2.0                           # distinct from the thin instability contours
LAM_MIN_LINE = "#2e8b57"                      # λ_min contours, labels and minimum line: seaborn "seagreen"
EXCLUDED = ("nonperturbative", "failed", "unscanned")   # regions where λ_min is not drawn
LEGEND_BOX = {"frameon": True, "facecolor": "white", "edgecolor": "none", "framealpha": 0.9}


def _swapped(scan: ScanResult | None) -> ScanResult | None:
    """Same scan with the two axes exchanged (arrays transposed)."""
    if scan is None:
        return None
    names = list(scan.axes)[::-1]
    return scan.map_points(np.transpose, axes={n: scan.axes[n] for n in names})


def _cropped(scan: ScanResult, limits: Limits) -> ScanResult:
    """Drop the grid lines outside the limits of each axis, keeping the nearest one outside
    so that the map still reaches the edges of the plot."""
    for a, n in enumerate(scan.axes):
        v = scan.axes[n]
        lo, hi = limits.get(n, (v[0], v[-1]))
        start = max(int(np.searchsorted(v, lo)) - 1, 0)
        stop = min(int(np.searchsorted(v, hi, side="right")) + 1, len(v))
        if start == 0 and stop == len(v):
            continue
        sl = tuple(slice(start, stop) if i == a else slice(None) for i in range(len(scan.axes)))
        scan = scan.map_points(_slicer(sl),
                               axes={k: (w[start:stop] if k == n else w) for k, w in scan.axes.items()})
    return scan


def _slicer(sl: tuple) -> Callable[[np.ndarray], np.ndarray]:
    """Function taking the slice sl of an array."""
    return lambda arr: arr[sl]


def _extended(scan: ScanResult, limits: Limits) -> ScanResult:
    """Extend each limited axis of a 2D scan to its limits, so that all plots with the same
    limits have the same axes.

    The added grid line at the upper end (larger couplings than scanned) is shown as
    non-perturbative, unless the outermost scanned line is stable; there it is not computed.
    At the lower end it takes the status of the outermost line if that is non-perturbative or
    stable, and 'unscanned' otherwise. Added lines have no μ_I; stable ones keep the minimum of
    λ of the outermost line.
    """
    if len(scan.axes) != 2:
        return scan
    for a, n in enumerate(scan.axes):
        if n not in limits:
            continue
        lo, hi = limits[n]
        for at_end, value in ((False, lo), (True, hi)):
            v = scan.axes[n]
            if (value <= v[-1]) if at_end else (value >= v[0]):
                continue
            edge = np.take(scan.status, -1 if at_end else 0, axis=a)
            if at_end:
                st = np.where(np.isin(edge, STABLE_KEYS), edge, "nonperturbative").astype(object)
            else:
                st = np.where(np.isin(edge, ("nonperturbative", *STABLE_KEYS)), edge,
                              "unscanned").astype(object)

            def add(arr, new, a=a, at_end=at_end):
                new = np.expand_dims(new, a)
                return np.concatenate([arr, new] if at_end else [new, arr], axis=a)

            nan = np.full(st.shape, np.nan)
            edges = scan.edges if scan.edges is not None else np.full(scan.status.shape, np.nan)
            if scan.edge_axis == n:
                # a region that is not in the scan starts right at the outermost scanned line
                outer = v[-1] if at_end else v[0]
                k = len(v) - 1 if at_end else 0
                new_e = np.where(st != edge, outer, np.nan)       # new region starts at the scan's end
                if at_end:
                    edges = np.copy(edges)
                    idx = tuple(k if i == a else slice(None) for i in range(2))
                    edges[idx] = np.where(np.isfinite(new_e), new_e, edges[idx])
                    edges = add(edges, nan)
                else:
                    edges = add(edges, new_e)
            else:
                edges = add(edges, nan)
            ax_vals = np.concatenate([v, [value]] if at_end else [[value], v])
            # the minimum of λ carries over from the outermost line where it is shown
            same = {k2: add(getattr(scan, k2), np.where(np.isin(st, STABLE_KEYS),
                                                       np.take(getattr(scan, k2), -1 if at_end else 0, axis=a),
                                                       np.nan))
                    for k2 in ("lam_min", "mu_min", "lam_low", "lam_jump") if getattr(scan, k2) is not None}
            if scan.stop_reason is not None:
                same["stop_reason"] = add(scan.stop_reason, np.full(st.shape, None, dtype=object))
            scan = scan.map_points(functools.partial(add, new=nan),
                                   axes={k2: (ax_vals if k2 == n else w) for k2, w in scan.axes.items()},
                                   status=add(scan.status, st), edges=edges, **same)
    return scan


# -- status regions with refined boundaries -----------------------------------

def _t(v, log: bool) -> np.ndarray:
    """Plot coordinate used for interpolation: log10 for M, the value itself otherwise."""
    return np.log10(v) if log else np.asarray(v, dtype=float)


def _segments(t: np.ndarray, statuses, edges_t: np.ndarray) -> list[tuple[float, float, str]]:
    """Status segments along one line of the grid, as (start, end, status) in plot coordinates.

    A segment ends where the status changes: at the boundary found by bisection if known
    (edges_t[k], between points k and k+1), else halfway. The first and last segments are
    open-ended (±inf), so the frame is never mistaken for a boundary.
    """
    out, lo = [], -np.inf
    for k in range(len(t) - 1):
        if statuses[k] != statuses[k + 1]:
            e = edges_t[k] if np.isfinite(edges_t[k]) else 0.5 * (t[k] + t[k + 1])
            out.append((lo, float(e), str(statuses[k])))
            lo = float(e)
    out.append((lo, np.inf, str(statuses[-1])))
    return out


def _inside(t: np.ndarray, segs: list[tuple[float, float, str]], key: str | frozenset, far: float) -> np.ndarray:
    """Signed distance (along the line) to the region with status ``key`` (or any of a set of
    statuses): > 0 inside, < 0 outside."""
    keys = key if isinstance(key, frozenset) else frozenset((key,))
    with np.errstate(invalid="ignore"):
        d = np.full(len(t), -far)
        for lo, hi, st in segs:
            if st in keys:
                d = np.maximum(d, np.minimum(t - lo, hi - t))
    return np.clip(d, -far, far)


def _line_fields(scan: ScanResult, along: str, edges: np.ndarray | None, keys: dict[str, str | frozenset],
                 n: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fields of _region_fields computed along one axis: for each region, (F, reliable).

    On each grid line along ``along`` the field is the signed distance to the region (bisected
    boundaries from ``edges``, else halfway), in units of the axis length; between grid lines
    it is interpolated linearly, including the extra lines of the adaptive refinement
    (scan.refined, see _refined_lines). reliable is False where one of the two neighbouring
    lines does not cross the region boundary at all: there the interpolated zero is only a
    guess halfway between the lines.
    """
    names = list(scan.axes)
    a = names.index(along)
    ed = edges if edges is not None else np.full(scan.status.shape, np.nan)
    st = scan.status
    if len(names) == 1:
        st, ed = st[None, :], ed[None, :]
    elif a == 0:                                   # put the bisection axis last
        st, ed = st.T, ed.T
    ta = _t(scan.axes[along], along in LOG_AXES)
    with np.errstate(invalid="ignore"):
        eda = _t(ed, along in LOG_AXES)
    fa = np.linspace(ta[0], ta[-1], n)
    span = abs(ta[-1] - ta[0]) or 1.0
    far = 10 * span + 1
    out = {}
    segs = [_segments(ta, srow, erow) for srow, erow in zip(st, eda)]
    to = np.zeros(1)
    if len(names) == 2:
        other = names[1 - a]
        to = _t(scan.axes[other], other in LOG_AXES)
        extra = _refined_lines(scan, along, other, to, segs)
        if extra:                                     # grid lines and refined lines, in order
            to = np.concatenate([to, [v for v, _ in extra]])
            segs = segs + [sg for _, sg in extra]
            order = np.argsort(to, kind="stable")
            to, segs = to[order], [segs[k] for k in order]
    for name, key in keys.items():
        cols = np.array([_inside(fa, sg, key, far) for sg in segs]) / span
        clipped = (np.abs(cols) >= far / span * (1 - 1e-9)).all(axis=1).astype(float)   # no boundary on the line
        if len(names) == 1:
            out[name] = (cols[0], np.full(n, clipped[0] == 0))
            continue
        fo = np.linspace(to.min(), to.max(), n)
        F = np.array([np.interp(fo, to, cols[:, i]) for i in range(n)]).T     # (other, along)
        ok = np.interp(fo, to, clipped) == 0                                   # both neighbours cross it
        R = np.repeat(ok[:, None], n, axis=1)
        out[name] = (F.T, R.T) if a == 0 else (F, R)
    return out


def _refined_lines(scan: ScanResult, along: str, other: str, to: np.ndarray,
                   segs: list[list[tuple[float, float, str]]]) -> list[tuple[float, list]]:
    """Extra lines between grid lines from the adaptive refinement of the boundaries.

    Each refined point (scan.refined) lies at a value of the other axis between two grid
    lines; there a line is built with the same sequence of regions as the two neighbours (it
    is used only if they have the same one), its boundaries placed half-way between theirs,
    except those that were bisected there. Returns (other-axis coordinate, segments).
    """
    if not scan.refined:
        return []
    log_a, log_o = along in LOG_AXES, other in LOG_AXES
    at: dict[float, list[tuple[str, str, float]]] = {}
    for ax, o, s1, s2, e in scan.refined:
        if ax == along and np.isfinite(e) and (not log_o or o > 0) and (not log_a or e > 0):
            at.setdefault(float(_t(o, log_o)), []).append((s1, s2, float(_t(e, log_a))))
    lines = []
    for v, points in at.items():
        j = int(np.searchsorted(to, v)) - 1
        if not 0 <= j < len(to) - 1:
            continue
        la, lb = segs[j], segs[j + 1]
        if [x[2] for x in la] != [x[2] for x in lb]:
            continue
        w = (v - to[j]) / (to[j + 1] - to[j])
        cuts = [(1 - w) * p[1] + w * q[1] for p, q in zip(la[:-1], lb[:-1])]    # interpolated
        free = list(points)
        for k in range(len(cuts)):
            pair = (la[k][2], la[k + 1][2])
            hit = next((pt for pt in free if (pt[0], pt[1]) == pair), None)
            if hit is not None:
                cuts[k] = hit[2]
                free.remove(hit)
        bounds = [-np.inf] + cuts + [np.inf]
        lines.append((v, [(bounds[k], bounds[k + 1], la[k][2]) for k in range(len(la))]))
    return lines


def _region_fields(scan: ScanResult, n: int = MAP_GRID) -> dict[str, np.ndarray]:
    """For each status, a field on the fine n x n grid (same grid as _refine) that is > 0 inside
    the region and crosses zero at its boundary (in units of the axis length).

    The boundary is located by bisection along the Yukawa axis (edges) and, in 2D scans, also
    along the other axis (cross_edges); the fields are interpolated linearly between grid
    lines, so the boundary is a smooth curve instead of the staircase of the grid cells. Where
    both directions cross the boundary their fields are blended, weighted towards the smaller
    distance (the direction that crosses the boundary more steeply), so boundaries running
    nearly parallel to one axis are still resolved by the other, without a corner where one
    direction takes over.
    """
    present = {str(x) for x in scan.status.flat}
    keys: dict[str, str | frozenset] = {k: k for k in present}
    stable_present = present & set(STABLE_KEYS)
    if len(stable_present) > 1:                  # the stable regions together (one green area)
        keys[STABLE_ANY] = frozenset(stable_present)
    names = list(scan.axes)
    along = scan.edge_axis if scan.edge_axis in names else names[-1]
    main = _line_fields(scan, along, scan.edges, keys, n)
    cross_axis = scan.cross_axis
    if cross_axis is None or scan.cross_edges is None:
        return {k: F for k, (F, _) in main.items()}
    other = _line_fields(scan, cross_axis, scan.cross_edges, keys, n)
    fields = {}
    for k, (F1, R1) in main.items():
        F2, R2 = other[k]
        # where both directions cross the boundary, a smooth blend weighted towards the smaller
        # distance (|F1|·F2 + |F2|·F1)/(|F1| + |F2|): no corner where one takes over from the other
        a1, a2 = np.abs(F1), np.abs(F2)
        with np.errstate(invalid="ignore", divide="ignore"):
            blend = np.where(a1 + a2 > 0, (a2 * F1 + a1 * F2) / (a1 + a2), 0.0)
        fields[k] = np.where(R1 & R2, blend, np.where(R2, F2, F1))
    return fields


STABLE_SMOOTH = 6                  # smoothing of the stable (green) regions, in fine-grid cells


def _smooth_stable(fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The fields of the stable regions smoothed with a Gaussian of width STABLE_SMOOTH cells,
    so that the green area has a smooth outline instead of the corners left by the grid (the
    boundary moves by much less than a scan cell). Other regions are unchanged."""
    from scipy.ndimage import gaussian_filter
    out = dict(fields)
    for key in (*STABLE_KEYS, STABLE_ANY):
        if key in out and out[key].ndim == 2:
            out[key] = gaussian_filter(out[key], STABLE_SMOOTH, mode="nearest")
    return out


def _traced_boundary(fields: dict[str, np.ndarray], d: np.ndarray, cells: list[int]) -> dict[str, np.ndarray]:
    """Fields with the boundary between the unstable and the stable (green) regions placed on
    the traced curve λ_low = 0 (d: signed distance to it, see _curve_distance; > 0 on the
    stable side, NaN away from it), so that it is the same curve the traced μ_I contours run
    into. Only within NEAR_CELLS scan cells of it; elsewhere (e.g. stable next to
    non-perturbative) the fields are unchanged."""
    if "unstable" not in fields or fields["unstable"].ndim != 2:
        return fields
    stable = [k for k in (STABLE_ANY, *STABLE_KEYS) if k in fields]
    if not stable:
        return fields
    c = NEAR_CELLS / max(min(cells) - 1, 1)
    U = fields["unstable"]
    out = dict(fields)
    green = fields.get(STABLE_ANY, fields[stable[-1]])
    near = np.isfinite(d) & (np.abs(U) < c) & (green > -c)
    out["unstable"] = np.where(near, -d, U)
    for k in stable:
        F = fields[k]
        if k == STABLE_ANY or len(stable) == 1:
            out[k] = np.where(near, d, F)
        else:   # one of several green regions: its boundary with the others stays as it was
            out[k] = np.where(near, np.minimum(d, F), F)
    return out


NEAR_CELLS = 1.5                   # band around the traced stable boundary (scan cells)


def _curves(scan: ScanResult, kind: str, level: float | None = None) -> list[Curve]:
    """The traced curves of a scan of one kind (and level), if any."""
    return [c for c in (scan.curves or []) if c.kind == kind and (level is None or c.level == level)
            and len(c.y) > 1]


def _curve_xy(scan: ScanResult, c: Curve) -> np.ndarray:
    """Points of a traced curve in the data coordinates of the map (x, y)."""
    nx, _ = scan.axes
    return np.column_stack([c.M, c.y] if nx == "M" else [c.y, c.M])


def _curve_distance(scan: ScanResult, curves: list[Curve], Xf: np.ndarray, Yf: np.ndarray,
                    width: float) -> np.ndarray:
    """Signed distance of the fine-grid points to the traced curves, in axis lengths (log
    axes in log space, as the region fields), positive on the side where the curve's function
    is above its level (Curve: on the right); NaN farther than width from every curve."""
    nx, ny = scan.axes
    xa, ya = scan.axes[nx], scan.axes[ny]

    def norm(vals: np.ndarray, ax: np.ndarray, name: str) -> np.ndarray:
        if name in LOG_AXES:
            lo, hi = np.log10(ax[0]), np.log10(ax[-1])
            with np.errstate(divide="ignore", invalid="ignore"):
                return (np.log10(vals) - lo) / (hi - lo)
        return (vals - ax[0]) / (ax[-1] - ax[0])

    P = np.column_stack([norm(Xf.ravel(), xa, nx), norm(Yf.ravel(), ya, ny)])
    best = np.full(len(P), np.inf)
    sign = np.zeros(len(P))
    # orientation: curves run with the side below their level on the left in the (M, y) plane
    flip = -1.0 if nx == "M" else 1.0
    for c in curves:
        xy = _curve_xy(scan, c)
        Q = np.column_stack([norm(xy[:, 0], xa, nx), norm(xy[:, 1], ya, ny)])
        Q = Q[np.all(np.isfinite(Q), axis=1)]
        if len(Q) < 2:
            continue
        lo_b, hi_b = Q.min(axis=0) - width, Q.max(axis=0) + width
        cand = np.flatnonzero(np.all((P > lo_b) & (P < hi_b), axis=1))
        if cand.size == 0:
            continue
        A, B = Q[:-1], Q[1:]
        AB = B - A
        L2 = np.maximum((AB ** 2).sum(axis=1), 1e-30)
        for chunk in np.array_split(cand, max(1, cand.size // 4000)):
            X = P[chunk][:, None, :]
            t = np.clip(((X - A) * AB).sum(axis=2) / L2, 0, 1)
            proj = A + t[..., None] * AB
            dist = np.hypot(*(X - proj).transpose(2, 0, 1))
            k = np.argmin(dist, axis=1)
            dk = dist[np.arange(len(chunk)), k]
            rel = P[chunk] - proj[np.arange(len(chunk)), k]
            cross = AB[k, 0] * rel[:, 1] - AB[k, 1] * rel[:, 0]       # > 0: left of the curve
            better = dk < best[chunk]
            best[chunk[better]] = dk[better]
            sign[chunk[better]] = np.where(cross[better] > 0, 1.0, -1.0) * flip
    d = np.where(best <= width, sign * np.where(np.isfinite(best), best, 0.0), np.nan)
    return d.reshape(Xf.shape)


# font sizes of the maps (pt at MAP_SIZE; a map is usually shown at about half that width)
TITLE_SIZE = 18                  # title (bold)
MAP_TICK = 14                    # tick numbers
MAP_AXIS_LABEL = 15              # axis labels
NAME_SIZE = 16                   # region names (bold)
NAME_SMALL = 12                  # ... where the region is too small for NAME_SIZE
LINE_LABEL = 12                  # contour numbers and the labels of the SM and metastability lines
CBAR_TICK, CBAR_LABEL = 14, 15   # the separate colour bar
TITLE_ALPHA = 0.7                # opacity of the white box behind the title of a map
MAP_SIZE = 6.0                   # side of the (square) figure of the 2D maps, inches
MAP_AXES = (0.15, 0.12, 0.82, 0.82)   # its plot area (figure fraction): left, bottom, width, height


def map_colorbar(path: Path, color_range: tuple[float, float]) -> None:
    """Horizontal colour bar of log10 μ_I for the maps of a run (all drawn with color_range),
    as a figure of its own to set above them in a LaTeX figure: same width as a map figure
    (MAP_SIZE), with the bar exactly as wide and placed as their plot area (MAP_AXES), so that
    with equal widths in LaTeX (e.g. both at \\linewidth) it lines up with the map below.
    Ticks at every integer and the label above the bar."""
    lo, hi = color_range
    fig = plt.figure(figsize=(MAP_SIZE, CBAR_HEIGHT))
    left, _, width, _ = MAP_AXES
    cax = fig.add_axes((left, 0.12, width, 0.28))
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(lo, hi), cmap=SEQ)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.locator = matplotlib.ticker.MultipleLocator(1)
    cb.update_ticks()
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cb.set_label(MU_I_LABEL, color=INK, fontsize=CBAR_LABEL)
    cax.tick_params(colors=INK, labelsize=CBAR_TICK)
    cb.outline.set_linewidth(0.6)
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


CBAR_HEIGHT = 1.1                # height of the colour-bar figure, inches


def map_legend(path: Path, *, include_cutoff: bool = False) -> None:
    """Legend of the regions of the maps, as a figure of its own of the same size as the colour
    bar of map_colorbar (MAP_SIZE x CBAR_HEIGHT), its rectangles spanning the same width and
    height as the bar: to set above a map next to the colour bar in a LaTeX figure.

    Left, under the title "Stability": the stable, metastable and unstable rectangles, filled with
    the colour of the region (the green of the stable regions, and the yellow and red that shade
    the metastable and unstable ones, fully opaque). Right, after a wider gap: the non-perturbative
    rectangle, white and hatched as that region in the maps, and a dark-green cutoff swatch
    when present in the maps. Each rectangle carries its name
    inside, written as the region names in the maps (_write_name: bold, white halo), at
    NAME_SIZE or smaller (down to NAME_SMALL) so that all names fit; the rectangles are as wide
    as their names need, plus an equal share of the remaining width."""
    fig = plt.figure(figsize=(MAP_SIZE, CBAR_HEIGHT))
    left, _, width, _ = MAP_AXES
    boxes = (("stable", STABLE_GREEN, None), ("metastable", META_YELLOW, None),
             ("unstable", UNSTABLE_RED, None), ("non-perturbative", "white", "/"))
    gaps = (0.025, 0.08, 0.03)
    if include_cutoff:
        boxes += (("early cutoff", CUTOFF_GREEN, None),)
        gaps = (0.018, 0.045, 0.018)
    gap, group_gap, pad = (fraction * width for fraction in gaps)
    avail = width - (len(boxes) - 2) * gap - group_gap
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]

    def text_width(text: str, size: float) -> float:
        """Width of a name at this size, as a fraction of the figure width."""
        t = fig.text(0, 0, text, fontsize=size, fontfamily=BOLD["fontfamily"])
        w = t.get_window_extent(renderer).width / fig.bbox.width
        t.remove()
        return w

    size: float = NAME_SIZE
    while size > NAME_SMALL and sum(text_width(n, size) + 2 * pad for n, _, _ in boxes) > avail:
        size -= 0.5
    need = [text_width(n, size) + 2 * pad for n, _, _ in boxes]
    extra = max(avail - sum(need), 0.0) / len(boxes)
    x, xs = left, []
    for i, ((name, colour, hatch), w) in enumerate(zip(boxes, need)):
        w += extra
        ax = fig.add_axes((x, 0.12, w, 0.28))
        ax.set_facecolor(colour)
        if hatch:
            with matplotlib.rc_context({"hatch.color": HATCH, "hatch.linewidth": HATCH_LW}):
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=colour,
                                       hatch=hatch, lw=0))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        _write_name(ax, 0.5, 0.5, name, size=size)          # as the region names in the maps
        xs.append((x, x + w))
        x += w + (group_gap if i == 2 else gap)
    # Match the bold, left-aligned Contours heading in the manuscript companion legend.
    fig.text(left, 0.49 / CBAR_HEIGHT, "Stability", ha="left", va="baseline",
             fontsize=16, color=INK, **BOLD)
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


SM_DASH = (0, (6, 3))     # the contour μ_I = μ_I^SM
SM_LINE_LW = 1.4
SM_LINE_TEXT = r"$\log_{{10}} \mu_I^{{\mathrm{{SM}}}} = {sm:.1f}$"     # label of the SM contour


def _sm_contour(ax, scan: ScanResult, sm: float | None, placed: list[np.ndarray]) -> None:
    """Dashed traced contour μ_I = μ_I^SM (sm: log10 of it), labelled on the line."""
    traced = _curves(scan, "mu_I_sm")
    if sm is None or not traced:
        return                         # the scan never reaches μ_I^SM
    cs = _curve_set(ax, scan, [sm], [traced], colors=INK, linewidths=SM_LINE_LW,
                    linestyles=[SM_DASH], zorder=2.2)
    _halo(cs, SM_LINE_LW + 1.6, 0.7)
    _label_line(ax, cs, SM_LINE_TEXT.format(sm=sm), placed)


def _curve_set(ax, scan: ScanResult, levels: list[float], curves: list[list[Curve]], **style):
    """Traced curves (one list per level) as a ContourSet, so that they are labelled like contours."""
    from matplotlib.contour import ContourSet
    return ContourSet(ax, levels, [[_curve_xy(scan, c) for c in cs] for cs in curves], **style)


def _halo(artist, width: float, alpha: float = 1.0) -> None:
    """White halo of the given width (points) around the lines or text of an artist."""
    artist.set_path_effects([patheffects.withStroke(linewidth=width, foreground="white", alpha=alpha)])


def _clip_region(ax, Xf: np.ndarray, Yf: np.ndarray, F: np.ndarray) -> PathPatch:
    """Clip path of the region F > 0 (a field on the fine grid), with its smooth boundary."""
    region = ax.contourf(Xf, Yf, F, levels=[0.0, float(F.max()) + 1.0], colors="none")
    clip = PathPatch(region.get_paths()[0], transform=ax.transData)
    region.remove()
    return clip


def _traced_contours(ax, scan: ScanResult):
    """The traced μ_I contours as a ContourSet, or None without them."""
    curves = _curves(scan, "mu_I")
    if not curves:
        return None
    levels = sorted({c.level for c in curves})
    return _curve_set(ax, scan, levels, [[c for c in curves if c.level == lvl] for lvl in levels],
                      colors=INK, linewidths=CONTOUR_LW)


def _fill_nan(Z: np.ndarray) -> np.ndarray:
    """Copy of Z with NaN cells filled by the nearest finite cell of the grid (drawing only:
    the colour map then continues under the opaque status regions up to their boundaries).

    Nearest in both grid directions, so that a boundary running along either axis is filled
    from the cells right next to it (near the stable region μ_I tends to the scale where λ
    has its minimum, which is what the neighbouring unstable cells show).
    """
    from scipy.ndimage import distance_transform_edt
    Z = np.array(Z, dtype=float)
    bad = ~np.isfinite(Z)
    if not bad.any() or bad.all():
        return Z
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return Z[tuple(idx)]


def plot_instability(path: Path, scan: ScanResult, overlay: ScanResult | None = None,
                     title: str | None = None, limits: Limits | None = None,
                     minima: bool | str = False, y_label: str | None = None,
                     color_range: tuple[float, float] | None = None, colour_map: bool = False) -> None:
    """μ_I against one parameter (curve) or two (colour map, M always on the x axis).

    limits: {axis name: (lowest, highest)} to show, e.g. {TR4: (1e-3, 1e3)}; other axes show
    the whole scan.
    minima: where λ has a minimum inside the running range, also show "mu" (or True)
    log10(μ_min/GeV), the scale of the minimum (cornflower blue): dashed contours over the map
    (2D), or a second panel (1D); or "lam": in 2D the metastable / unstable split of the
    unstable region at λ_min = scan.meta_lambda (see _metastability_2d), in 1D λ_min itself.
    y_label: label of the Tr[(YY†)²]^(1/4) axis of a map (model setting "y_label"; None: that name).
    colour_map: colour a map by log10 μ_I (else white under the lines and regions);
    color_range: (lowest, highest) log10 μ_I of its colours (None: the scan's own range).
    """
    what = "mu" if minima is True else (minima or None)
    limits = limits or {}
    names = list(scan.axes)
    if len(names) == 2 and names[1] == "M":
        scan, overlay = _swapped(scan) or scan, _swapped(overlay)
    scan = _extended(_cropped(scan, limits), limits)
    overlay = _extended(_cropped(overlay, limits), limits) if overlay is not None else None
    if scan.lam_min is None:
        what = None
    if what and len(scan.axes) == 1:
        fig, (ax, ax_min) = plt.subplots(2, 1, figsize=(7.2, 7.2), sharex=True,
                                         gridspec_kw={"height_ratios": [1.6, 1]})
        _style(ax_min)
    elif len(scan.axes) == 2:            # maps: square figure, square plot area at a fixed place
        fig = plt.figure(figsize=(MAP_SIZE, MAP_SIZE))
        ax = fig.add_axes(MAP_AXES)
    else:
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
    _style(ax)
    sm = np.log10(scan.sm_mu_I) if scan.sm_mu_I else None
    if len(scan.axes) == 1:
        _instability_1d(ax, scan, overlay, sm, limits)
        if what:
            _minima_1d(ax_min, scan, what)
    fixed = ", ".join((f"$M$ = {v:.3g} GeV" if k == "M" else f"{namer_parameter_label(k)} = {v:.3g}")
                      for k, v in scan.fixed.items())
    full_title = (title or "Higgs instability scale") + (f"\n{fixed}" if fixed else "")
    if len(scan.axes) == 2:              # maps: the title in a box in the top left corner
        _instability_2d(fig, ax, scan, overlay, sm, limits, what, y_label,
                        color_range if colour_map else None, full_title, colour_map)
    else:
        ax.set_title(full_title, color=INK, fontsize=11, loc="left")
    if len(scan.axes) != 2:              # maps keep MAP_AXES (lined up with map_colorbar)
        fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def _instability_1d(ax, scan: ScanResult, overlay: ScanResult | None, sm: float | None,
                    limits: Limits) -> None:
    """One scanned parameter: log10 μ_I against it, the SM value as a dotted line, and
    shaded bands where the points are stable, non-perturbative or failed.
    """
    (n,) = scan.axes
    x = scan.axes[n]
    ax.plot(x, np.log10(scan.mu_I), color=SERIES[0], lw=2, marker="o", ms=3, label=r"$\mu_I$ (native betas)")
    if overlay is not None:
        ax.plot(x, np.log10(overlay.mu_I), color=INK, lw=1, ls="--", label=r"$\mu_I$ (PyR@TE betas)")
    if sm is not None:
        ax.axhline(sm, color=INK2, lw=1, ls=":", label=rf"SM: $\mu_I=10^{{{sm:.2f}}}$ GeV")
    logx = n in LOG_AXES
    tx = _t(x, logx)
    edges = scan.edges if scan.edges is not None else np.full(len(x), np.nan)
    with np.errstate(invalid="ignore"):
        segs = _segments(tx, scan.status, _t(edges, logx))
    for key, hatch, lab, colour in SHADED:
        first = True
        for lo, hi, st in segs:
            if st == key:
                lo, hi = max(lo, tx[0]), min(hi, tx[-1])
                ax.axvspan(10 ** lo if logx else lo, 10 ** hi if logx else hi, color=colour or NEUTRAL,
                           alpha=1.0 if colour else 0.35,
                           hatch=hatch, lw=0, label=lab if first else None, zorder=SHADE_ZORDER)
                first = False
    ax.set_xlabel(namer_parameter_label(n), color=INK)
    ax.set_ylabel(MU_I_LABEL, color=INK)
    if logx:
        ax.set_xscale("log")
    if n in limits:
        ax.set_xlim(max(x[0], limits[n][0]), min(x[-1], limits[n][1]))
    ax.legend(fontsize=8, **LEGEND_BOX)


def _minima_1d(ax, scan: ScanResult, what: str = "mu") -> None:
    """Panel under the 1D μ_I curve: log10 of μ_min, the scale where λ has its minimum ("mu"),
    or λ_min, its value there ("lam"), against the scanned parameter (gaps where λ has no
    minimum inside the running range)."""
    (n,) = scan.axes
    assert scan.mu_min is not None and scan.lam_min is not None
    y = np.log10(scan.mu_min) if what == "mu" else np.asarray(scan.lam_min, dtype=float)
    colour = MIN_LINE if what == "mu" else LAM_MIN_LINE
    ax.plot(scan.axes[n], y, color=colour, lw=1.5, ls=MIN_DASH, marker="o", ms=3)
    ax.set_ylabel(MU_MIN_LABEL if what == "mu" else LAM_MIN_LABEL, color=INK)
    ax.set_xlabel(namer_parameter_label(n), color=INK)


def _map_axes(ax, scan: ScanResult, limits: Limits, y_label: str | None) -> tuple[bool, bool]:
    """Scales, limits and labels of a map (scales first: labels are placed in screen
    coordinates); returns whether x and y are on log scales."""
    nx, ny = scan.axes
    xa, ya = scan.axes[nx], scan.axes[ny]
    logx, logy = nx in LOG_AXES, ny in LOG_AXES
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
        if ny == TR4R:                          # narrow log range: plain numbers at 1, 2, 3, 5 x 10^k
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 3, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(*limits.get(nx, (xa[0], xa[-1])))
    ax.set_ylim(*limits.get(ny, (ya[0], ya[-1])))
    ax.set_xlabel(namer_parameter_label(nx), color=INK, fontsize=MAP_AXIS_LABEL)
    ax.set_ylabel(y_label if (ny == TR4R and y_label) else namer_parameter_label(ny), color=INK, fontsize=MAP_AXIS_LABEL)
    ax.tick_params(labelsize=MAP_TICK)
    ax.grid(visible=False, which="both")
    return logx, logy


def _map_title(ax, title: str):
    """The title of a map, bold, in a framed semi-transparent box in the top left corner."""
    bold = re.sub(r"\$(.+?)\$", lambda m: r"$\mathbf{" + m.group(1) + "}$", title)
    return ax.text(0.02, 0.98, bold, transform=ax.transAxes, ha="left", va="top",
                   fontsize=TITLE_SIZE, color=INK, zorder=8, **BOLD,
                   bbox={"boxstyle": "square,pad=0.35", "facecolor": (1, 1, 1, TITLE_ALPHA),
                         "edgecolor": INK, "linewidth": 0.6})


def _refined(scan: ScanResult, V: np.ndarray, logx: bool, logy: bool) -> np.ndarray:
    """V (on the scan grid; NaN where undefined, filled from the nearest point) on the fine grid."""
    nx, ny = scan.axes
    return _refine(scan.axes[nx], scan.axes[ny], _fill_nan(V), logx, logy)[2]


def _instability_2d(fig, ax, scan: ScanResult, overlay: ScanResult | None, sm: float | None,
                    limits: Limits, minima: str | None = None, y_label: str | None = None,
                    color_range: tuple[float, float] | None = None, title: str | None = None,
                    colour_map: bool = False) -> None:
    """Two scanned parameters: the traced integer contours of log10 μ_I (running/curves.py)
    over the stable / non-perturbative / failed regions, the traced SM contour, PyR@TE contours
    if given, and (colour_map) a colour map of log10 μ_I below. With minima ("mu" or "lam"),
    the scale of the minimum of λ (see _minima_2d) or the metastable / unstable split (see
    _metastability_2d) on top.
    """
    nx, ny = scan.axes
    xa, ya = scan.axes[nx], scan.axes[ny]
    logx, logy = _map_axes(ax, scan, limits, y_label)
    fields = _smooth_stable(_region_fields(scan))
    Xf, Yf, Zf = _refine(xa, ya, _fill_nan(np.log10(scan.mu_I)), logx, logy)
    bounds = _curves(scan, "lam_low", 0.0)
    if bounds:                                 # the stable boundary is the traced curve
        cell = NEAR_CELLS / max(min(len(xa), len(ya)) - 1, 1)
        fields = _traced_boundary(fields, _curve_distance(scan, bounds, Xf, Yf, 2 * cell), [len(xa), len(ya)])
    cutoff_paths = [_curve_xy(scan, curve) for curve in _curves(scan, CUTOFF_REGION)]
    if cutoff_paths:
        grid = np.column_stack([_t(Xf.ravel(), logx), _t(Yf.ravel(), logy)])
        inside = np.zeros(len(grid), dtype=bool)
        for path in cutoff_paths:
            log_path = np.column_stack([_t(path[:, 0], logx), _t(path[:, 1], logy)])
            inside ^= PlotPath(log_path).contains_points(grid)
        inside = inside.reshape(Xf.shape)
        for key in {key for key, *_ in SHADED} | {STABLE_ANY}:
            if key in fields:
                fields[key] = np.where(inside, -2 / MAP_GRID, fields[key])
        path = PlotPath.make_compound_path(*(PlotPath(p, closed=True) for p in cutoff_paths))
        ax.add_patch(PathPatch(path, facecolor=CUTOFF_GREEN, edgecolor="none", zorder=SHADE_ZORDER + 0.1))
    if colour_map:                             # on a fixed range when given (shared by a run's maps)
        vmin, vmax = color_range if color_range is not None else (None, None)
        ax.pcolormesh(Xf, Yf, Zf, cmap=SEQ, shading="gouraud", rasterized=True, vmin=vmin, vmax=vmax,
                      zorder=MAP_ZORDER)
    labels_at: list[np.ndarray] = []           # label positions, shared by all lines
    title_text = _map_title(ax, title) if title else None
    # labels keep clear of the hatched regions and of the title (drawn first, for its extent)
    _hatch_clearance(ax, fields, Xf, Yf, overlap=0.5 / MAP_GRID,
                     texts=[title_text] if title_text is not None else [])
    if title_text is not None:
        _record_box(ax, title_text)
    # pointer labels keep off the status regions
    shaded = [fields[k] > 0 for k, *_ in SHADED if k in fields] + \
        ([fields[STABLE_ANY] > 0] if STABLE_ANY in fields else [])
    ax._hf_regions = _raster(ax, Xf, Yf, np.logical_or.reduce(shaded)) if shaded else None
    # The single lines with long labels (the SM contour, the metastability line) are labelled
    # first: their labels need the most room, and the μ_I numbers then fit around them.
    _sm_contour(ax, scan, sm, labels_at)
    if minima == "lam":
        _metastability_2d(ax, scan, Xf, Yf, logx, logy, fields, labels_at)
    cs = _traced_contours(ax, scan)
    if cs is not None:
        _halo(cs, 1.8, 0.5)
        _label_contours(ax, cs, placed=labels_at)
    _status_regions(ax, fields, Xf, Yf, overlap=0.5 / MAP_GRID)
    _matching_band(ax, scan, Xf, Yf, logx, logy, fields)
    if overlay is not None and np.isfinite(np.log10(overlay.mu_I)).sum() > 3:
        Zo = np.where(fields.get("unstable", Zf) > 0, _refined(overlay, np.log10(overlay.mu_I), logx, logy),
                      np.nan)
        ax.contour(Xf, Yf, Zo, levels=cs.levels if cs is not None else 5,
                   colors=SERIES[1], linewidths=0.8, linestyles="--")
    if minima == "mu":
        _minima_2d(ax, scan, Xf, Yf, logx, logy, labels_at, fields)


def _metastability_2d(ax, scan: ScanResult, Xf: np.ndarray, Yf: np.ndarray, logx: bool, logy: bool,
                      fields: dict[str, np.ndarray], placed: list[np.ndarray]) -> None:
    """Metastability over the map: inside the unstable region, the traced line where the lowest
    λ along the running (λ_min, or λ where the running stops if it is still decreasing; see
    meta_value) is scan.meta_lambda; above it (shallower) the region is shaded yellow (metastable),
    below it (deeper) red (unstable)."""
    level = scan.meta_lambda
    unst = fields.get("unstable")
    if scan.lam_low is None or unst is None or not (unst > 0).any():
        return
    lam_min = scan.lam_min if scan.lam_min is not None else np.full(scan.status.shape, np.nan)
    if scan.searched_regions:
        values = np.fmin(scan.lam_low, lam_min)
    else:
        with np.errstate(invalid="ignore"):
            mu_max = float(np.nanmax(np.where(scan.status == "stable", scan.mu_stop, np.nan))) \
                if (scan.status == "stable").any() else float(np.nanmax(scan.mu_stop))
        values = meta_value(scan.lam_low, lam_min, scan.mu_stop, mu_max)
    V = np.where(scan.status == "unstable", values, np.nan).astype(float)
    if not np.isfinite(V).any():
        return
    Vf = _refined(scan, V, logx, logy)
    clip = _clip_region(ax, Xf, Yf, unst)       # everything clipped to the unstable region
    lines = _meta_lines(level, scan.meta_lambda_low)
    traced = {lv: _curves(scan, "lam_low", lv) for lv, *_ in lines}
    if any(traced.values()):    # near a traced line, the shading follows it exactly (the nearest line)
        nx, ny = scan.axes
        cell = NEAR_CELLS / max(min(len(scan.axes[nx]), len(scan.axes[ny])) - 1, 1)
        gx, gy = np.gradient(Vf, 1.0 / (Vf.shape[0] - 1), 1.0 / (Vf.shape[1] - 1))
        slope = np.nan_to_num(np.hypot(gx, gy), nan=1.0) + 1e-12
        nearest = np.full(Vf.shape, np.inf)
        for lv, curves in traced.items():
            if curves:
                dm = _curve_distance(scan, curves, Xf, Yf, cell)
                closer = np.isfinite(dm) & (np.abs(dm) < nearest)
                Vf = np.where(closer, lv + dm * slope, Vf)
                nearest = np.where(closer, np.abs(dm), nearest)
    bounds, colours = _meta_bands(float(np.nanmin(Vf)), float(np.nanmax(Vf)), level, scan.meta_lambda_low)
    shade = ax.contourf(Xf, Yf, Vf, levels=bounds, colors=colours, zorder=SHADE_ZORDER, antialiased=True)
    shade.set_clip_path(clip)
    for lv, alpha, lw, fs in lines:
        if lv == HIDDEN_META_LEVEL or not traced[lv]:
            continue
        line = _curve_set(ax, scan, [lv], [traced[lv]], colors=META_LINE, linewidths=lw,
                          linestyles=[META_DASH], zorder=3, alpha=alpha)
        _halo(line, lw + 1.6, 0.9 * alpha)
        line.set_clip_path(clip)
        # the equality is always written on its line (it may cross contours)
        _label_line(ax, line, rf"$\lambda(\mu_*) = {lv:g}$", placed,
                    box=META_LABEL_BOX if lv == scan.meta_lambda_low else None, on_line=True,
                    fontsize=fs)


def _meta_lines(level: float, low: float | None) -> list[tuple[float, float, float, float]]:
    """The metastability lines: (λ, opacity, line width, label font size). Alone, the meta_lambda
    line in full; with a second level low, that one in full too (black, dash-dotted) and the
    meta_lambda line thin, with a smaller label."""
    if low is None:
        return [(level, 1.0, META_LINE_LW, LINE_LABEL)]
    return [(level, 1.0, META_THIN_LW, META_SMALL), (low, 1.0, META_LINE_LW, LINE_LABEL)]


def _meta_bands(lo: float, hi: float, level: float, low: float | None) -> tuple[list[float], list]:
    """Levels and colours of the metastability shading of a field ranging over [lo, hi]: red
    below the lowest level (low if given, else level), yellow above."""
    edge = low if low is not None else level
    return [min(lo, edge) - 1, edge, max(hi, edge) + 1], [UNSTABLE_RED, META_YELLOW]


RASTER = 320                  # name placement: the frame as a RASTER x RASTER grid (axes fraction)


def _raster(ax, Xf: np.ndarray, Yf: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A fine-grid mask on the placement raster [row = y, column = x] (nearest grid point)."""
    pos = (ax.transData + ax.transAxes.inverted()).transform(np.column_stack([Xf.ravel(), Yf.ravel()]))
    pos = pos.reshape(*Xf.shape, 2)
    x_along_1 = Xf.shape[1] > 1 and Xf[0, 1] != Xf[0, 0]
    M = mask if x_along_1 else mask.T
    P = pos if x_along_1 else pos.transpose(1, 0, 2)
    ux, vy = P[0, :, 0], P[:, 0, 1]
    c = (np.arange(RASTER) + 0.5) / RASTER
    ix = np.clip(np.searchsorted(ux, c), 0, len(ux) - 1)
    iy = np.clip(np.searchsorted(vy, c), 0, len(vy) - 1)
    return M[np.ix_(iy, ix)]


def _busy(ax) -> np.ndarray:
    """Placement raster of what labels must not cover: the drawn lines (contours, the SM and
    metastability lines) and the texts already written."""
    from matplotlib.collections import QuadMesh
    from matplotlib.contour import ContourSet
    from scipy.ndimage import binary_dilation
    busy = np.zeros((RASTER, RASTER), bool)
    to_axes = ax.transAxes.inverted().transform

    def mark(pts: np.ndarray) -> None:
        if len(pts) < 2:
            return
        seg = np.diff(pts, axis=0)
        n = np.maximum(1, (np.hypot(*seg.T) * RASTER * 2).astype(int))
        dense = np.concatenate([pts[k] + np.outer(np.linspace(0, 1, n[k], endpoint=False), seg[k])
                                for k in range(len(seg))] + [pts[-1:]])
        ok = np.all((dense >= 0) & (dense < 1), axis=1)
        idx = (dense[ok] * RASTER).astype(int)
        busy[idx[:, 1], idx[:, 0]] = True

    for art in list(ax.collections) + list(ax.lines):
        if isinstance(art, QuadMesh) or (isinstance(art, ContourSet) and art.filled) or not art.get_visible():
            continue
        tr = art.get_transform()
        paths = art.get_paths() if hasattr(art, "get_paths") else [art.get_path()]
        for path in paths:
            for poly in path.to_polygons(closed_only=False):
                if len(poly):
                    mark(to_axes(tr.transform(poly)))
    busy = binary_dilation(busy, iterations=2)
    rend = ax.figure.canvas.get_renderer()
    frame = ax.get_window_extent(rend)
    for t in ax.texts:
        if not t.get_visible() or not t.get_text():
            continue
        bb = t.get_window_extent(rend)
        x0, x1 = (bb.x0 - frame.x0) / frame.width, (bb.x1 - frame.x0) / frame.width
        y0, y1 = (bb.y0 - frame.y0) / frame.height, (bb.y1 - frame.y0) / frame.height
        c0, c1 = max(int(x0 * RASTER) - 2, 0), min(int(x1 * RASTER) + 3, RASTER)
        r0, r1 = max(int(y0 * RASTER) - 2, 0), min(int(y1 * RASTER) + 3, RASTER)
        busy[r0:r1, c0:c1] = True
    return busy


def _text_cells(ax, text: str, fontsize: float, bold: bool) -> tuple[int, int]:
    """Size (rows, columns) of a text on the placement raster, with a small margin."""
    probe = ax.text(0.5, 0.5, text, transform=ax.transAxes, fontsize=fontsize, **(BOLD if bold else {}))
    rend = ax.figure.canvas.get_renderer()
    bb, frame = probe.get_window_extent(rend), ax.get_window_extent(rend)
    probe.remove()
    return (int(np.ceil(bb.height / frame.height * RASTER)) + 4,
            int(np.ceil(bb.width / frame.width * RASTER)) + 6)


def _free_boxes(ok: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Share of each raster cell's text box (centred on it) where ok holds; 0 where the box
    would leave the frame."""
    from scipy.ndimage import uniform_filter
    share = uniform_filter(ok.astype(float), size=(rows, cols), mode="constant", cval=0.0)
    edge = np.zeros_like(share, dtype=bool)
    edge[rows // 2 + 1: RASTER - rows // 2 - 1, cols // 2 + 1: RASTER - cols // 2 - 1] = True
    return np.where(edge, share, 0.0)


NAME_INSIDE = 0.8             # share of a region name's box that must lie inside its region


def _write_name(ax, x: float, y: float, text: str, ha: str = "center", size: float = NAME_SIZE) -> None:
    t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="center", fontsize=size, color=INK, zorder=6,
                **BOLD)
    _halo(t, 2.5, 0.8)


def _region_text(ax, Xf: np.ndarray, Yf: np.ndarray, mask: np.ndarray | None, text: str,
                 min_share: float = 0.002, left: bool = False,
                 placed: list[np.ndarray] | None = None, bottom: bool = False,
                 names: list | None = None, pointer: bool = True) -> bool:
    """Write a region's name inside it, in a spot where the whole name lies in the region and
    covers no line or other text: the deepest such spot (left: the rightmost, right-aligned and
    as low as possible, i.e. just above the region's lower boundary (the non-perturbative strip);
    bottom: the lowest, just above the lower edge, centred on the region's stretch there).
    If there is no such spot, the name goes nearby with a pointer (_annotate_near).
    With names (a list), the request is only recorded there, to be written once all lines are
    drawn (see _instability_2d)."""
    if mask is None or not mask.any() or mask.mean() < min_share:
        return True
    if names is not None:
        names.append((mask, text, left, bottom))
        return True
    from scipy.ndimage import distance_transform_edt
    region = _raster(ax, Xf, Yf, mask)
    if not region.any():
        return True
    depth = distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
    free = ~_busy(ax)
    for size in (NAME_SIZE, NAME_SMALL):       # a smaller font before resorting to a pointer
        rows, cols = _text_cells(ax, text, size, True)
        # room: nothing drawn under the name, and most of it (NAME_INSIDE) inside the region
        fits = (_free_boxes(free, rows, cols) >= 0.999) & (_free_boxes(region, rows, cols) >= NAME_INSIDE)
        if not fits.any():
            continue
        r, c = np.argwhere(fits).T
        if bottom:                       # lowest spots, then the middle of the region there
            low = r <= r.min() + 2
            cols_low = np.flatnonzero(region[r.min()])
            mid = 0.5 * (cols_low.min() + cols_low.max()) if cols_low.size else c[low].mean()
            k = np.flatnonzero(low)[np.argmin(np.abs(c[low] - mid))]
        elif left:                       # "edge" mode: rightmost spots, the lowest of them, i.e.
            rgt = c >= c.max() - 2           # right-aligned just above the region's lower boundary
            k = np.flatnonzero(rgt)[np.argmin(r[rgt])]
            x = (c[k] + cols // 2 - 3 + 0.5) / RASTER
            _write_name(ax, x, (r[k] + 0.5) / RASTER, text, ha="right", size=size)
            return True
        else:
            k = int(np.argmax(depth[r, c]))
        _write_name(ax, (c[k] + 0.5) / RASTER, (r[k] + 0.5) / RASTER, text, size=size)
        return True
    if not pointer:                      # no room inside: the caller retries with a pointer later
        return False
    i, j = np.unravel_index(int(np.argmax(depth)), depth.shape)
    _annotate_near(ax, np.array([(j + 0.5) / RASTER, (i + 0.5) / RASTER]), text, placed,
                   fontsize=NAME_SIZE, bold=True)
    return True




def _annotate_near(ax, target: np.ndarray, text: str, placed: list[np.ndarray] | None,
                   fontsize: float = LINE_LABEL, bold: bool = False, box: tuple | None = None,
                   colour: str = INK) -> None:
    """Label with a pointer: the text in the nearest spot around target (axes fraction) where
    it covers no line or other text (rings of growing radius), with a thin line to target."""
    rows, cols = _text_cells(ax, text, fontsize, bold)
    cover = getattr(ax, "_hf_regions", None)
    hatched = getattr(ax, "_hf_hatch_mask", None)          # never on a hatched region
    if hatched is not None:
        cover = hatched if cover is None else (cover | hatched)
    busy = _busy(ax)
    share = _free_boxes(~busy & (~cover if cover is not None else True), rows, cols)
    def crossed(c: np.ndarray) -> int:
        """Number of lines and texts the pointer from c to target runs over (leaving out its
        ends: the line at target, the text at c)."""
        along = np.linspace(0.15, 0.75, max(8, int(2 * RASTER * np.hypot(*(c - target)))))[:, None]
        pts = np.clip(((target + along * (c - target)) * RASTER).astype(int), 0, RASTER - 1)
        hit = busy[pts[:, 1], pts[:, 0]]
        return int(np.sum(hit[1:] & ~hit[:-1]) + hit[0])

    # the free spot whose pointer crosses the least, nearest first; else the freest spot
    best, best_key = None, (np.inf, np.inf)
    for rad in (0.08, 0.11, 0.15, 0.2, 0.26, 0.33, 0.42):
        for ang in np.radians(np.arange(0, 360, 15)):
            c = target + rad * np.array([np.cos(ang), np.sin(ang)])
            if not (0 < c[0] < 1 and 0 < c[1] < 1):
                continue
            sh = share[int(c[1] * RASTER), int(c[0] * RASTER)]
            key = (crossed(c), 0.0) if sh >= 0.999 else (np.inf, -sh)
            if key < best_key:
                best, best_key = c, key
        if best_key[0] == 0:
            break
    if best is None:
        return
    a = ax.annotate(text, xy=tuple(target), xycoords="axes fraction", xytext=tuple(best),
                    textcoords="axes fraction", ha="center", va="center", fontsize=fontsize,
                    color=colour, zorder=7, **(BOLD if bold else {}),
                    arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.7, "shrinkA": 3, "shrinkB": 0})
    _halo(a, 2.5, 0.8)
    if box is not None:
        a.set_bbox({"boxstyle": "square,pad=0.25", "facecolor": box, "edgecolor": "none"})
        _contain_label_box(ax, a)
        best = np.asarray(a.get_position())
    _record_box(ax, a)
    if placed is not None:
        placed.append(np.asarray(best))


def _mu_min_levels(vals: np.ndarray) -> tuple[np.ndarray, str]:
    """Contour levels of log10 μ_min (values vals): the integers in their range (half-integers
    if there is none), but none right at the top of the range, where it would run along the
    wide dashed line (the minimum reaching the end of the running) and wiggle around it."""
    levels, fmt = np.arange(np.ceil(vals.min()), np.floor(vals.max()) + 1), "%d"
    if not levels.size:
        levels, fmt = np.arange(np.ceil(2 * vals.min()), np.floor(2 * vals.max()) + 1) / 2, "%g"
    near_top = levels > vals.max() - 0.25
    if near_top.any() and not near_top.all():
        levels = levels[~near_top]
    return levels, fmt


def _minima_2d(ax, scan: ScanResult, Xf: np.ndarray, Yf: np.ndarray, logx: bool, logy: bool,
               labels_at: list[np.ndarray], status_fields: dict[str, np.ndarray]) -> None:
    """Scale of the minimum of λ over the map: cornflower-blue dashed labelled contours of
    log10(μ_min/GeV) where λ has a minimum inside the running range (see _mu_min_levels),
    with cornflower shading between them (more opaque for lower μ_min), and a thicker dashed
    line where the minimum appears (beyond it λ still decreases where the running stops), the
    boundary located by bisection (scan.min_edges). Not drawn in the non-perturbative / failed
    / unscanned regions, nor in the stable ones (status_fields, see _region_fields).
    labels_at: positions of labels already drawn, which these labels avoid.
    """
    if scan.lam_min is None or scan.mu_min is None or not np.isfinite(np.asarray(scan.lam_min, float)).any():
        return
    labels = scan.minimum_labels()
    edges = scan.edges if scan.edges is not None else np.full(labels.shape, np.nan)
    if scan.min_edges is not None:            # min / nomin from min_edges, the rest from the status edges
        edges = np.where(np.isfinite(scan.min_edges), scan.min_edges, edges)
    cross = scan.cross_edges
    if cross is not None and scan.min_cross_edges is not None:
        cross = np.where(np.isfinite(scan.min_cross_edges), scan.min_cross_edges, cross)
    fields = _region_fields(replace(scan, status=labels, edges=edges, cross_edges=cross))
    F = fields["min"]
    shown = np.ones_like(F, dtype=bool)
    for key in EXCLUDED:
        if key in fields:
            shown &= fields[key] <= 0
    if "nomin" in fields:
        edge = ax.contour(Xf, Yf, np.where(shown, F, np.nan), levels=[0.0], colors=MIN_LINE,
                          linewidths=2 * CONTOUR_LW, linestyles=[MIN_DASH], zorder=3)
        _halo(edge, 2.4, 0.5)
    L = np.where(labels == "min", np.log10(np.asarray(scan.mu_min, dtype=float)), np.nan).astype(float)
    Lf = _refined(scan, L, logx, logy)
    # shading and contours clipped to where λ has a (negative) minimum: its smooth boundary is
    # the wide dashed line; not in the stable (green) regions, where the minimum is positive
    drawn = shown.copy()
    for key in (*STABLE_KEYS, STABLE_ANY):
        if key in status_fields:
            drawn &= status_fields[key] <= 0
    inside = np.where(drawn, F, -1.0)
    vals = L[np.isfinite(L)]
    if not (inside > 0).any() or not vals.size or np.ptp(vals) == 0:
        return
    clip = _clip_region(ax, Xf, Yf, inside)
    levels, fmt = _mu_min_levels(vals)
    if not levels.size:
        return
    # shading between the contours, MIN_SHADE more opaque after each towards lower μ_min
    # (never opaque), under the status regions, so the stable region stays plain green
    bounds = np.unique(np.concatenate([[vals.min()], levels, [vals.max()]]))
    if bounds.size > 1:
        start, step, cap = MIN_SHADE
        alphas = np.minimum(start + step * np.arange(bounds.size - 1)[::-1], cap)
        rgb = matplotlib.colors.to_rgb(MIN_LINE)
        bounds[0], bounds[-1] = bounds[0] - 1e-6, bounds[-1] + 1e-6
        shade = ax.contourf(Xf, Yf, Lf, levels=bounds, colors=[(*rgb, float(al)) for al in alphas],
                            zorder=SHADE_ZORDER, antialiased=True)
        shade.set_clip_path(clip)
    # lines only inside the region (a few fine cells beyond it, cut by the clip), so that
    # their labels are inside too
    cs = ax.contour(Xf, Yf, np.where(inside > -3.0 / MAP_GRID, Lf, np.nan), levels=levels, colors=MIN_LINE,
                    linewidths=CONTOUR_LW, linestyles=[MIN_DASH], zorder=3)
    _halo(cs, 1.8, 0.5)
    cs.set_clip_path(clip)
    _label_contours(ax, cs, fmt=fmt, colour=MIN_LINE, placed=labels_at)


LABEL_BOX = (0.1, 0.053)        # half-free zone around a contour label (axes fraction): width, height
LABEL_LINE_GAP_PT = 3.0         # gap between an (upright) contour number and its cut line (points)
HATCHED_KEYS = tuple(k for k, hatch, *_ in SHADED if hatch)   # hatched regions: never under a label
LABEL_HALO_PT = 5.0             # clearance of a label from a hatched region beyond its text (points)


def _hatch_clearance(ax, fields: dict[str, np.ndarray], Xf: np.ndarray, Yf: np.ndarray,
                     overlap: float = 0.0, texts: list | None = None) -> None:
    """Store on ax the distance (display px) from any point (axes fraction) to the nearest
    hatched region (non-perturbative, failed, unscanned, gauge non-perturbative), as drawn by
    _status_regions (from -overlap): ax._hf_hatch (a function, None without such regions) and
    the raster mask ax._hf_hatch_mask. Contour labels keep a clearance from them. The boxes of
    texts already drawn (e.g. the title) are kept clear in the same way."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    masks = [fields[k] > -overlap for k in HATCHED_KEYS if k in fields]
    ax._hf_hatch, ax._hf_hatch_mask = None, None
    R = (_raster(ax, Xf, Yf, np.logical_or.reduce(masks)) if masks
         else np.zeros((RASTER, RASTER), bool))
    renderer = ax.figure.canvas.get_renderer()
    for t in texts or []:
        t.draw(renderer)                      # updates the frame of the text to its size
        frame = t.get_bbox_patch() or t
        (x0, y0), (x1, y1) = ax.transAxes.inverted().transform(frame.get_window_extent(renderer).get_points())
        c = (np.arange(RASTER) + 0.5) / RASTER
        R[np.ix_((c >= y0) & (c <= y1), (c >= x0) & (c <= x1))] = True
    if not R.any():
        return
    D = distance_transform_edt(~R, sampling=(ax.bbox.height / RASTER, ax.bbox.width / RASTER))

    def distance(points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(points)
        return map_coordinates(D, [pts[:, 1] * RASTER - 0.5, pts[:, 0] * RASTER - 0.5],
                               order=1, mode="nearest")
    ax._hf_hatch, ax._hf_hatch_mask = distance, R


def _label_box_frame(ax, text):
    """Full rotated/padded white box and the plot frame, with a 3 pt inset."""
    renderer = ax.figure.canvas.get_renderer()
    if hasattr(text, "update_positions"):
        text.update_positions(renderer)
    text.update_bbox_position_size(renderer)
    patch = text.get_bbox_patch()
    bounds = patch.get_window_extent(renderer) if patch is not None else text.get_window_extent(renderer)
    return bounds, ax.bbox.padded(-renderer.points_to_pixels(3))


def _label_box_inside(ax, text) -> bool:
    bounds, frame = _label_box_frame(ax, text)
    return (bounds.x0 >= frame.x0 and bounds.x1 <= frame.x1 and
            bounds.y0 >= frame.y0 and bounds.y1 <= frame.y1)


def _contain_label_box(ax, text) -> None:
    """Keep a callout's full padded box inside the plot frame."""
    bounds, frame = _label_box_frame(ax, text)
    frame = frame.padded(-0.01)  # avoid rounding back onto the allowed edge
    if bounds.width > frame.width or bounds.height > frame.height:
        factor = 0.99 * min(frame.width / bounds.width, frame.height / bounds.height)
        text.set_fontsize(text.get_fontsize() * factor)
        bounds, frame = _label_box_frame(ax, text)
        frame = frame.padded(-0.01)
    shift = np.array([np.clip(0, frame.x0 - bounds.x0, frame.x1 - bounds.x1),
                      np.clip(0, frame.y0 - bounds.y0, frame.y1 - bounds.y1)])
    transform = text.get_transform()
    text.set_position(transform.inverted().transform(transform.transform(text.get_position()) + shift))


def _label_line(ax, cs, text: str, placed: list[np.ndarray], box: tuple | None = None,
                on_line: bool = False, fontsize: float = LINE_LABEL) -> None:
    """Label a single-level line (the SM contour, the metastability line) with a longer text:
    where it crosses x = 0.8, 0.7, 0.9, 0.6 or 0.5 of the frame (right of the column of the μ_I
    labels) clear of the labels already placed, else at the best spot along the line. box: face
    colour (RGBA) of a rectangle behind the text (which keeps its white halo)."""
    to_axes = (ax.transData + ax.transAxes.inverted()).transform
    to_data = (ax.transAxes + ax.transData.inverted()).transform
    segs = [to_axes(sg) for sg in cs.allsegs[0] if len(sg) > 1]
    fs = fontsize
    if not segs:
        return
    # A line of which only a short piece is drawn (e.g. the SM contour in a corner of the map)
    # is labelled with a pointer: the text written along it would hide most of it.
    if not on_line and _shown_length(ax, segs) < SHORT_LINE_FACTOR * _text_width(ax, text, fs):
        target = _line_target(segs, np.array([0.8, 0.5]))
        if target is not None:
            _annotate_near(ax, target, text, placed, fontsize=fs, box=box)
        return
    spot = _line_label_spot(ax, segs, text, box, fontsize=fs)
    if spot is None and on_line:         # always on its line: over other texts if need be,
        spot = _line_label_spot(ax, segs, text, box, avoid_texts=False, fontsize=fs)      # then hatching
        if spot is None:
            spot = _line_label_spot(ax, segs, text, box, avoid_texts=False, avoid_hatch=False, fontsize=fs)
    if spot is None:                     # no room anywhere on the line: label nearby, with a pointer
        target = _line_target(segs, np.array([0.8, 0.5]))
        if target is not None:
            _annotate_near(ax, target, text, placed, fontsize=fs, box=box)
        return
    placed.append(spot)
    paths, xy, count = list(cs.get_paths()), list(getattr(cs, "labelXYs", [])), len(getattr(cs, "labelTexts", []))
    texts = ax.clabel(cs, levels=list(cs.levels), manual=[tuple(to_data(spot[None, :])[0])],
                      fmt={cs.levels[0]: text}, fontsize=fs, inline=True,
                      inline_spacing=6)
    added = texts[count:]
    for t in added:
        t.set_color(INK)
        _halo(t, 2.5)
        if box is not None:
            t.set_bbox({"boxstyle": "square,pad=0.25", "facecolor": box, "edgecolor": "none"})
    if box is not None and not on_line and any(not _label_box_inside(ax, t) for t in added):
        _undo_labels(cs, count, paths, xy)
        placed[:] = [p for p in placed if p is not spot]
        _annotate_near(ax, spot, text, placed, fontsize=fs, box=box)
        return
    for t in added:
        _record_box(ax, t)


def _line_label_spot(ax, segs: list[np.ndarray], text: str, box: tuple | None,
                     avoid_texts: bool = True, avoid_hatch: bool = True,
                     fontsize: float = LINE_LABEL) -> np.ndarray | None:
    """Spot on a line (axes fraction) for its long label, written along the line: the text
    (its frame with box) must fit inside the frame, clear of the texts already written
    (_label_boxes) and of the hatched regions. Among such spots, the one nearest
    x = 0.8 (right of the column of the μ_I numbers), preferring flatter stretches of line."""
    from matplotlib.text import Text
    renderer = ax.figure.canvas.get_renderer()
    t = Text(0, 0, text, figure=ax.figure, fontsize=fontsize)
    ext = t.get_window_extent(renderer)
    pad = 2 * 0.25 * fontsize * ax.figure.dpi / 72 if box is not None else 0.0
    w, h = ext.width + pad, ext.height + pad                  # display px
    W, H = ax.bbox.width, ax.bbox.height
    pts, dirs = _dense_points(segs)
    if not len(pts):
        return None
    angle = np.arctan2(dirs[:, 1] * H, dirs[:, 0] * W)          # line direction on screen
    c, s_ = np.abs(np.cos(angle)), np.abs(np.sin(angle))
    hx, hy = (w * c + h * s_) / 2 / W, (w * s_ + h * c) / 2 / H   # half sizes of the rotated text
    hatch = getattr(ax, "_hf_hatch", None)
    clear = (hatch(pts) >= 0.5 * np.hypot(w, h) + LABEL_HALO_PT * ax.figure.dpi / 72
             if hatch is not None and avoid_hatch else np.ones(len(pts), bool))
    boxes = _label_boxes(ax) if avoid_texts else []
    score = np.abs(pts[:, 0] - 0.8) + 0.15 * s_
    for i in np.argsort(score, kind="stable"):
        if clear[i] and _box_free((pts[i, 0] - hx[i], pts[i, 1] - hy[i],
                                   pts[i, 0] + hx[i], pts[i, 1] + hy[i]), boxes):
            return pts[i]
    return None




SHORT_LINE_FACTOR = 2.0   # a line shown over less than this many label widths gets a pointer


def _shown_length(ax, segs: list[np.ndarray]) -> float:
    """Length (display px) of the part of a line (axes fraction) inside the frame."""
    scale = np.array([ax.bbox.width, ax.bbox.height])
    total = 0.0
    for xy, arc in _runs(segs):
        s = np.linspace(0, arc[-1], max(2, int(np.ceil(arc[-1] / 0.002)) + 1))
        P = np.column_stack([np.interp(s, arc, xy[:, j]) for j in (0, 1)])
        inside = np.all((P >= 0) & (P <= 1), axis=1)
        steps = np.hypot(*(np.diff(P, axis=0) * scale).T)
        total += float(steps[inside[:-1] & inside[1:]].sum())
    return total


def _text_width(ax, text: str, fontsize: float = LINE_LABEL) -> float:
    """Width (display px) of a line label."""
    from matplotlib.text import Text
    t = Text(0, 0, text, figure=ax.figure, fontsize=fontsize)
    return t.get_window_extent(ax.figure.canvas.get_renderer()).width


def _gap(p: np.ndarray, placed: list[np.ndarray]) -> float:
    """Distance from p to the nearest placed label in units of LABEL_BOX (> 1: no overlap)."""
    w, h = LABEL_BOX
    return min((max(abs(p[0] - q[0]) / w, abs(p[1] - q[1]) / h) for q in placed), default=np.inf)


LABEL_PAD = 0.008       # free space kept between two labels, and from the frame (axes fraction)
Box = tuple[float, float, float, float]      # x0, y0, x1, y1 (axes fraction)


def _label_boxes(ax) -> list[Box]:
    """Boxes of the texts written on a map so far (labels, pointer texts, the title):
    later labels are placed so as not to overlap them."""
    if not hasattr(ax, "_hf_boxes"):
        ax._hf_boxes = []
    return ax._hf_boxes


def _record_box(ax, t) -> None:
    """Add the box of a drawn text (with its frame, if any) to _label_boxes(ax)."""
    renderer = ax.figure.canvas.get_renderer()
    ext = t.get_window_extent(renderer)
    if t.get_bbox_patch() is not None:
        t.update_bbox_position_size(renderer)
        ext = matplotlib.transforms.Bbox.union([ext, t.get_bbox_patch().get_window_extent(renderer)])
    (x0, y0), (x1, y1) = ax.transAxes.inverted().transform(ext.get_points())
    _label_boxes(ax).append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))


def _box_free(box: Box, boxes: list[Box], pad: float = LABEL_PAD) -> bool:
    """True if box lies inside the frame and clear (by pad) of all boxes."""
    x0, y0, x1, y1 = box
    if x0 < pad or y0 < pad or x1 > 1 - pad or y1 > 1 - pad:
        return False
    return all(x1 + pad <= a0 or a1 + pad <= x0 or y1 + pad <= b0 or b1 + pad <= y0
               for a0, b0, a1, b1 in boxes)


def _runs(segs: list[np.ndarray]):
    """The finite, connected pieces of a level's lines (a break at NaN, e.g. a log-axis
    singularity, is never bridged): (points, cumulative arc length) for each."""
    for xy in segs:
        idx = np.flatnonzero(np.all(np.isfinite(xy), axis=1))
        for run in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
            if len(run) < 2:
                continue
            pts = xy[run]
            arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
            keep = np.r_[True, np.diff(arc) > 1e-12]
            if keep.sum() > 1:
                yield pts[keep], arc[keep]


def _dense_points(segs: list[np.ndarray], step: float = 0.004) -> tuple[np.ndarray, np.ndarray]:
    """Points every ~step (axes fraction) along a level's lines, and the line direction there."""
    pts, dirs = [], []
    for xy, arc in _runs(segs):
        s = np.linspace(0, arc[-1], max(2, int(np.ceil(arc[-1] / step)) + 1))
        k = np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(arc) - 2)
        pts.append(np.column_stack([np.interp(s, arc, xy[:, j]) for j in (0, 1)]))
        dirs.append(xy[k + 1] - xy[k])
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(pts), np.concatenate(dirs)


def _contour_label_rotation(lines, scale=(1.0, 1.0), widths=None):
    """Predicted angle (degrees, upright: in [-90, 90]) of a level's line at a point, in display
    coordinates (scale: display size of the axes): the chord over the label's width (widths, in
    display units) centred on the nearest point of the line, as Matplotlib rotates labels; a local
    tangent alone can miss a bend covered by a two-digit number."""
    scale = np.asarray(scale, float)
    paths = {lvl: list(_runs([np.asarray(sg) * scale for sg in segs])) for lvl, segs in lines}

    def rotation(level, point):
        best_distance, angle = np.inf, 90.0
        p = np.asarray(point) * scale
        for xy, arc in paths[level]:
            delta = np.diff(xy, axis=0)
            fraction = np.clip(np.sum((p - xy[:-1]) * delta, axis=1) / np.sum(delta ** 2, axis=1), 0, 1)
            distance = np.sum((xy[:-1] + fraction[:, None] * delta - p) ** 2, axis=1)
            k = int(np.argmin(distance))
            if distance[k] >= best_distance:
                continue
            best_distance, direction = distance[k], delta[k]
            half_width = 0.5 * widths[level] if widths is not None else 0.0
            if half_width > 0:
                centre = arc[k] + fraction[k] * (arc[k + 1] - arc[k])
                ends = centre + np.array([-half_width, half_width])
                if np.allclose(xy[0], xy[-1]):
                    ends %= arc[-1]
                chord = np.column_stack([np.interp(ends, arc, xy[:, j]) for j in (0, 1)])
                direction = chord[1] - chord[0]
            angle = (np.degrees(np.arctan2(direction[1], direction[0])) + 90) % 180 - 90
        return float(angle)
    return rotation


def _path_cost(points: np.ndarray) -> float:
    """How far the path through the labels (in level order) is from a straight column:
    bends above all (unit tangents, so independent of the unequal contour spacings), then its
    tilt from the vertical, its length and its distance from the middle of the frame."""
    if len(points) < 2:
        return 0.0
    steps = np.diff(points, axis=0)
    lengths = np.maximum(np.hypot(*steps.T), 1e-9)
    tangents = steps / lengths[:, None]
    turns = np.sum(np.diff(tangents, axis=0) ** 2)
    tilt = np.mean(tangents[:, 0] ** 2)          # sin² of the angle from the vertical
    return float(4.0 * turns + 1.0 * tilt + 0.05 * lengths.sum() + 0.002 * np.mean((points[:, 0] - 0.5) ** 2))


MAX_INLINE_TILT = 40.0          # (unused: numbers are written upright on their line whatever its slope)
GUIDE_SLOPES = (0.0, -0.4, 0.4, -0.8, 0.8)    # guide lines: x = xc + slope (y - 1/2)


def _contour_label_spots(lines: list[tuple[float, list[np.ndarray]]],
                         placed: list[np.ndarray], margin: float,
                         rotation: Callable | None = None,
                         keep_out: tuple[Callable, dict[float, float]] | None = None,
                         sizes: dict[float, tuple[float, float]] | None = None,
                         obstacles: list[Box] | None = None) -> dict[float, np.ndarray]:
    """One label spot (axes fraction) per contour level, on its own line, such that the path
    through the labels is as straight and as nearly vertical as possible (_path_cost).

    A spot is allowed on the line whatever its slope where the label keeps margin from the frame (with sizes, the half width and
    height of each number in axes fraction: their true boxes plus LABEL_PAD), clear of the other
    labels (LABEL_BOX around placed, or the boxes obstacles with sizes) and, with
    keep_out = (distance, radius), radius[level] display px from the hatched regions
    (distance(points) in px). Candidate layouts follow guide lines across the frame (columns and
    slanted lines, GUIDE_SLOPES): each level takes a free spot where the guide crosses its line,
    else the free spot on its line nearest the guide. The best layouts are refined jointly, each
    label moving along its own line (SLSQP). Levels with no allowed spot are left out.
    """
    from scipy.optimize import minimize
    rotation = rotation or _contour_label_rotation(lines)
    hatch, radius = keep_out if keep_out is not None else (None, {})
    occupied = np.asarray(placed, float).reshape(-1, 2)
    boxes = np.asarray(obstacles or [], float).reshape(-1, 4)
    half = {lvl: np.asarray(sizes[lvl], float) if sizes else 0.5 * np.asarray(LABEL_BOX) for lvl, _ in lines}
    edge = {lvl: np.maximum(half[lvl] + LABEL_PAD, margin) if sizes else np.array([margin, margin])
            for lvl, _ in lines}

    # the lines: pieces (points, arc), and the angle of the labels along them (as a function of
    # the arc length, so that it need not be found again for every trial spot)
    runs = {lvl: list(_runs(segs)) for lvl, segs in lines}
    grids = {lvl: [np.linspace(0, 1, max(2, int(np.ceil(arc[-1] / 0.005)) + 1)) for _, arc in pieces]
             for lvl, pieces in runs.items()}
    spots = {lvl: [np.column_stack([np.interp(t * arc[-1], arc, xy[:, j]) for j in (0, 1)])
                   for t, (xy, arc) in zip(grids[lvl], pieces)] for lvl, pieces in runs.items()}
    tilts = {lvl: [np.abs([rotation(lvl, p) for p in P]) for P in spots[lvl]] for lvl in runs}

    def single(lvl, P: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Constraints of labels of a level alone (>= 0 where allowed) at points P, arc T along
        pieces R of its line: frame, other texts, hatching, tilt."""
        P = np.atleast_2d(P)
        g = [np.min(np.c_[P - edge[lvl], 1 - edge[lvl] - P], axis=1) / 0.02]
        if sizes and len(boxes):
            lo, hi = P - half[lvl], P + half[lvl]
            gx = np.maximum(boxes[None, :, 0] - hi[:, None, 0], lo[:, None, 0] - boxes[None, :, 2])
            gy = np.maximum(boxes[None, :, 1] - hi[:, None, 1], lo[:, None, 1] - boxes[None, :, 3])
            g.append(np.min(np.maximum(gx, gy) - LABEL_PAD, axis=1) / 0.02)
        elif not sizes and len(occupied):
            g.append(np.min(np.max(np.abs(P[:, None] - occupied) / LABEL_BOX, axis=2), axis=1) - 1.001)
        if hatch is not None:
            g.append((hatch(P) - radius[lvl]) / radius[lvl])
        R, T = np.atleast_1d(R), np.atleast_1d(T)
        tilt = np.empty(len(T))
        for r in np.unique(R):
            tilt[R == r] = np.interp(T[R == r], grids[lvl][r], tilts[lvl][r])
        return np.min(np.vstack(g), axis=0)

    def clear(lvl, P: np.ndarray, taken: dict) -> np.ndarray:
        """Clearance of labels of a level at points P from the labels taken ({level: point}):
        >= 0 where their boxes, padded, do not overlap."""
        if not taken:
            return np.full(len(P), np.inf)
        Q = np.array(list(taken.values()))
        need = (np.array([half[o] for o in taken]) + half[lvl] + LABEL_PAD if sizes
                else np.asarray(LABEL_BOX)[None, :])
        return np.min(np.max(np.abs(P[:, None, :] - Q[None]) / need[None], axis=2), axis=1) - 1.001

    cand = {}                                   # allowed spots, every ~0.005 along the lines
    for lvl, pieces in runs.items():
        if pieces:
            P = np.concatenate(spots[lvl])
            R = np.concatenate([np.full(len(t), r) for r, t in enumerate(grids[lvl])])
            T = np.concatenate(grids[lvl])
            ok = single(lvl, P, R, T) >= 0
            if ok.any():
                cand[lvl] = P[ok], R[ok], T[ok]
    if not cand:
        return {}
    levels = sorted(cand)

    def crossings(lvl, xc: float, slope: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the guide x = xc + slope (y - 1/2) crosses the level's line: points, pieces, arc."""
        ps, rs, ts = [], [], []
        for r, (xy, arc) in enumerate(runs[lvl]):
            f = xy[:, 0] - xc - slope * (xy[:, 1] - 0.5)
            k = np.flatnonzero((f[:-1] * f[1:] <= 0) & (f[:-1] != f[1:]))
            u = f[k] / (f[k] - f[k + 1])
            ps.append(xy[k] + u[:, None] * (xy[k + 1] - xy[k]))
            rs.append(np.full(len(k), r))
            ts.append((arc[k] + u * (arc[k + 1] - arc[k])) / arc[-1])
        P, R, T = np.concatenate(ps), np.concatenate(rs), np.concatenate(ts)
        ok = single(lvl, P, R, T) >= 0 if len(P) else np.zeros(0, bool)
        return P[ok], R[ok], T[ok]

    def layout(xc: float, slope: float) -> dict:
        """Greedy layout along one guide: {level: (point, piece, arc)}."""
        hits = {lvl: crossings(lvl, xc, slope) for lvl in levels}
        out: dict = {}
        taken: dict = {}
        for lvl in sorted(levels, key=lambda lv: len(hits[lv][0])):    # fewest options first
            P, R, T = hits[lvl]
            free = np.flatnonzero(clear(lvl, P, taken) >= 0) if len(P) else np.zeros(0, int)
            if len(free):
                i = free[np.argmin(np.abs(P[free, 1] - 0.5))]
                out[lvl], taken[lvl] = (P[i], R[i], T[i]), P[i]
        for lvl in levels:                          # missed by the guide: nearest free spot
            if lvl in out:
                continue
            P, R, T = cand[lvl]
            free = np.flatnonzero(clear(lvl, P, taken) >= 0)
            if len(free):
                i = free[np.argmin(np.abs(P[free, 0] - xc - slope * (P[free, 1] - 0.5)))]
                out[lvl], taken[lvl] = (P[i], R[i], T[i]), P[i]
        return out

    def score(lay: dict) -> tuple:
        return (len(lay), -_path_cost(np.array([lay[lv][0] for lv in sorted(lay)])))

    allx = np.concatenate([cand[lvl][0][:, 0] for lvl in levels])
    xcs = np.unique(np.r_[np.linspace(margin, 1 - margin, 41),
                          np.concatenate([np.quantile(cand[lvl][0][:, 0], [0, 0.5, 1]) for lvl in levels])])
    xcs = xcs[(xcs >= allx.min() - 0.3) & (xcs <= allx.max() + 0.3)]
    layouts = sorted((layout(xc, sl) for sl in GUIDE_SLOPES for xc in xcs), key=score, reverse=True)
    best = layouts[0]
    if len(best) < 3:
        return {lvl: best[lvl][0] for lvl in best}

    # joint refinement of the best layouts: one arc coordinate per label along its own piece
    best_points = {lvl: best[lvl][0] for lvl in best}
    best_cost = _path_cost(np.array([best_points[lv] for lv in sorted(best)]))
    seen: list[dict] = []
    for lay in layouts:
        if len(lay) < len(best) or len(seen) >= 3:
            break
        if any(lay.keys() == s.keys() and all(np.allclose(lay[k][0], s[k][0], atol=0.02) for k in lay)
               for s in seen):
            continue
        seen.append(lay)
        order = sorted(lay)
        pieces = [runs[lvl][lay[lvl][1]] for lvl in order]

        def at(t: np.ndarray, pieces=pieces) -> np.ndarray:
            return np.array([[np.interp(ti * arc[-1], arc, xy[:, j]) for j in (0, 1)]
                             for (xy, arc), ti in zip(pieces, t)])

        pieces_at = [lay[lvl][1] for lvl in order]

        def constraints(t: np.ndarray, order=order, at=at, pieces_at=pieces_at) -> np.ndarray:
            P = at(t)
            own = [single(lvl, p, r, ti)[0] for lvl, p, r, ti in zip(order, P, pieces_at, t)]
            pairs = [clear(order[i], P[i:i + 1], dict(zip(order[i + 1:], P[i + 1:])))
                     for i in range(len(order) - 1)]
            return np.r_[own, np.concatenate(pairs)]

        t0 = np.array([lay[lvl][2] for lvl in order])
        res = minimize(lambda t, at=at: _path_cost(at(t)), t0, method="SLSQP",
                       bounds=[(0.0, 1.0)] * len(order),
                       constraints={"type": "ineq", "fun": constraints}, options={"ftol": 1e-9, "maxiter": 250})
        for t in (res.x, t0):
            cost = _path_cost(at(t))
            if np.min(constraints(t)) >= -1e-7 and cost < best_cost - 1e-12:
                best_points, best_cost = dict(zip(order, at(t))), cost
                break
    return best_points


def _undo_labels(cs, count: int, paths: list, xy: list) -> None:
    """Remove the labels of a ContourSet after the first count, and restore its uncut lines."""
    while len(cs.labelTexts) > count:
        cs.pop_label()
    cs.set_paths(paths)
    cs.labelXYs[:] = xy


def _line_target(segs: list[np.ndarray], near: np.ndarray, margin: float = 0.06) -> np.ndarray | None:
    """Point of a line (axes fraction) for a pointer to it: the one nearest near, at least margin
    inside the frame (else just inside it)."""
    pts, _ = _dense_points(segs)
    for m in (margin, 0.005):
        ok = np.all((pts > m) & (pts < 1 - m), axis=1)
        if ok.any():
            return pts[ok][np.argmin(np.hypot(*(pts[ok] - near).T))]
    return None


def _label_contours(ax, cs, margin: float = 0.07, fmt: str | dict = "%d",
                    colour: str = INK, placed: list[np.ndarray] | None = None) -> None:
    """Label each contour level once with its upright number, on its line, along a straight path
    (see _contour_label_spots), clear of the other texts and of the hatched regions. Numbers are
    upright and sit on their line whatever its slope; a level with no room on its line gets no
    number (never a pointer)."""
    from matplotlib.text import Text
    to_axes = (ax.transData + ax.transAxes.inverted()).transform
    to_data = (ax.transAxes + ax.transData.inverted()).transform
    placed = placed if placed is not None else []
    lines = [(lvl, [to_axes(sg) for sg in segs if len(sg) > 1]) for lvl, segs in zip(cs.levels, cs.allsegs)]
    lines = [(lvl, segs) for lvl, segs in lines if segs]
    renderer = ax.figure.canvas.get_renderer()
    extents = {lvl: Text(0, 0, cs.get_text(lvl, fmt), figure=ax.figure, fontsize=LINE_LABEL)
               .get_window_extent(renderer) for lvl, _ in lines}
    W, H = ax.bbox.width, ax.bbox.height
    rotation = _contour_label_rotation(lines, (W, H), {lvl: e.width for lvl, e in extents.items()})
    hatch = getattr(ax, "_hf_hatch", None)
    halo = LABEL_HALO_PT * ax.figure.dpi / 72
    # a label, whatever its rotation, lies within its half-diagonal of its centre
    keep_out = None if hatch is None else (
        hatch, {lvl: 0.5 * np.hypot(e.width, e.height) + halo for lvl, e in extents.items()})
    sizes = {lvl: (e.width / 2 / W, e.height / 2 / H) for lvl, e in extents.items()}   # upright numbers
    spots = _contour_label_spots(lines, placed, margin, rotation, keep_out, sizes, obstacles=list(_label_boxes(ax)))
    chain = np.mean(list(spots.values()), axis=0) if spots else np.array([0.5, 0.5])
    for lvl, segs in lines:
        if lvl not in spots:                   # no room on its line: the number is left out
            continue
        paths, xy, count = list(cs.get_paths()), list(getattr(cs, "labelXYs", [])), len(getattr(cs, "labelTexts", []))
        # Numbers are written upright whatever the slope of their line. clabel cuts the line over
        # the label's width along it (plus inline_spacing on each side); an upright label on a
        # line at angle θ covers it over min(w/|cos θ|, h/|sin θ|), so widen the cut to that,
        # plus a gap, so that the line never runs into the number.
        e = extents[lvl]
        angle = np.radians(rotation(lvl, spots[lvl]))
        c, s_ = abs(np.cos(angle)), abs(np.sin(angle))
        covered = min(e.width / c if c > 1e-6 else np.inf, e.height / s_ if s_ > 1e-6 else np.inf)
        spacing = max(covered - e.width, 0.0) / 2 + LABEL_LINE_GAP_PT * ax.figure.dpi / 72
        # one level at a time: with all levels eligible, clabel can snap a position onto a
        # neighbouring line in a dense group
        ax.clabel(cs, levels=[lvl], manual=[tuple(to_data(spots[lvl][None, :])[0])], fmt=fmt,
                  fontsize=LINE_LABEL, inline=True, inline_spacing=spacing)
        added = cs.labelTexts[count:]
        # clabel may move a number along its line onto a hatched region: then the uncut line is
        # restored and the number left out (numbers never get a pointer)
        hatched = keep_out is not None and any(keep_out[0](to_axes(np.atleast_2d(t.get_position())))[0] <
                                               keep_out[1][lvl] - halo for t in added)
        if hatched:
            _undo_labels(cs, count, paths, xy)
            continue
        for t in added:
            t.set_rotation(0)                  # upright, centred on its line
        # clabel may also move a number along its line onto another text (e.g. a label with a
        # pointer): then the number is left out
        boxes = [ax.transAxes.inverted().transform(t.get_window_extent(renderer).get_points()) for t in added]
        if not all(_box_free((b[0, 0], b[0, 1], b[1, 0], b[1, 1]), _label_boxes(ax), pad=0.0) for b in boxes):
            _undo_labels(cs, count, paths, xy)
            continue
        placed.append(spots[lvl])
        for t in added:
            t.set_color(colour)
            _halo(t, 2.5)
            _record_box(ax, t)


MATCH_LIMIT = 1.0               # |λ_full(M) - λ_SM(M)| above this: one-loop matching unreliable
MATCH_BAND = (0.25, 0.25, 0.25, 0.22)   # semi-transparent grey over those points (no legend)


def _matching_band(ax, scan: ScanResult, Xf: np.ndarray, Yf: np.ndarray, logx: bool, logy: bool,
                   fields: dict[str, np.ndarray]) -> None:
    """Shade, semi-transparently, the points where the one-loop threshold correction moves λ at
    M by more than MATCH_LIMIT (scan.lam_jump): perturbation theory is not reliable there, but
    the results are kept. Not over the hatched (non-perturbative) regions."""
    if scan.lam_jump is None or not np.isfinite(scan.lam_jump).any():
        return
    J = _refined(scan, np.abs(np.asarray(scan.lam_jump, float)), logx, logy) - MATCH_LIMIT
    for key in HATCHED_KEYS:
        if key in fields:
            J = np.where(fields[key] > 0, -1.0, J)
    if not (J > 0).any():
        return
    ax.contourf(Xf, Yf, J, levels=[0.0, float(J.max()) + 1.0], colors=[MATCH_BAND],
                zorder=STATUS_ZORDER + 0.02, antialiased=True)


NONPERT_EDGE_LW = 0.8           # solid line along the boundary of the non-perturbative region


def _status_regions(ax, fields: dict[str, np.ndarray], Xf: np.ndarray, Yf: np.ndarray,
                    overlap: float = 0.0) -> None:
    """Regions where the scan is stable (green) or non-perturbative / failed / unscanned
    (grey, hatched). Each region is the area where its field (see _region_fields) is positive.
    It is opaque and drawn above the contours but below annotations, from -overlap, so that its
    smooth boundary is the edge of the map: no gaps or steps from the fine grid."""
    for key, hatch, _, colour in SHADED:
        F = fields.get(key)
        if F is None or not (F > 0).any():
            continue
        if key == "stable" and STABLE_ANY in fields:
            # one green area for all stable regions (the gauge non-perturbative ones are hatched on top)
            F = fields[STABLE_ANY]
        with matplotlib.rc_context({"hatch.color": HATCH, "hatch.linewidth": HATCH_LW}):
            ax.contourf(Xf, Yf, F, levels=[-overlap, float(F.max()) + 1.0], colors=[colour or REGION],
                        hatches=[hatch], zorder=STATUS_ZORDER, antialiased=True)
        if key == "nonperturbative":           # its lower side, inside the frame: a solid line
            ax.contour(Xf, Yf, F, levels=[-overlap], colors=INK, linewidths=NONPERT_EDGE_LW,
                       linestyles="solid", zorder=STATUS_ZORDER + 0.01)


# --------------------------------------------------------------------------
# Trace plot
# --------------------------------------------------------------------------

def plot_traces(path: Path, res: SampleResult, title: str | None = None, y_label: str | None = None,
                colour_map: bool = False, color_range: tuple[float, float] | None = None) -> None:
    """μ_I at fixed M over the (Tr(YY†), Tr((YY†)²)) plane, from the sampled Yukawa points,
    in the style of the maps (plot_instability): square figure with the plot area at MAP_AXES,
    the title (the particle and its representation, and M) in a box in the top left corner,
    the integer contours of log10 μ_I as labelled black lines and the SM contour dashed.

    log10 μ_I is interpolated linearly on the triangulation of the samples and drawn only
    inside the sampled region, which is outlined; the rest of the plane is not reachable with
    that field content. If all samples lie on a curve (one Yukawa direction, e.g. the 1N seesaw), the
    curve is drawn with the integer values of log10 μ_I marked on it. With lam_meta (samples
    from this version on) the unstable region is split as on the maps: metastable (yellow) and
    unstable (red), with a dash-dotted contour at the displayed metastability threshold. The stable samples form a
    green region (green band on a curve), as on the maps; non-perturbative ones are grey markers. colour_map: colour the sampled region by
    log10 μ_I (on color_range when given), as the maps.
    """
    fig = plt.figure(figsize=(MAP_SIZE, MAP_SIZE))
    ax = fig.add_axes(MAP_AXES)
    _style(ax)
    ax.grid(visible=False, which="both")
    ok = np.isfinite(res.tr2) & np.isfinite(res.tr4)
    uns = ok & (res.status == "unstable")
    x, y4, z = res.tr2[uns], res.tr4[uns], np.log10(res.mu_I[uns])
    lam_meta = getattr(res, "lam_meta", None)
    lam_meta = np.asarray(lam_meta, dtype=float)[uns] if lam_meta is not None else None
    y = y4 ** 0.25                              # drawn as [Tr((YY†)²)]^(1/4)
    ratio = y4 / np.maximum(x, 1e-300) ** 2
    on_curve = len(x) < 10 or np.ptp(ratio) <= 1e-6 * np.median(ratio)   # Tr² ∝ Tr²: one direction
    tri = None if on_curve else _sample_triangulation(x, y)
    xs_all, ys_all = res.tr2[ok], res.tr4[ok] ** 0.25
    ax.set_xlim(0, 1.04 * float(xs_all.max()))
    ax.set_ylim(0, 1.04 * float(ys_all.max()))
    ax.set_xlabel(TRACE_LABELS[TR2], color=INK, fontsize=MAP_AXIS_LABEL)
    ax.set_ylabel(y_label or TRACE_LABELS[TR4R], color=INK, fontsize=MAP_AXIS_LABEL)
    ax.tick_params(labelsize=MAP_TICK)
    placed: list[np.ndarray] = []
    if title:
        M = res.M
        p = np.log10(M)
        m_text = rf"$M=10^{{{p:.0f}}}$ GeV" if abs(p - round(p)) < 1e-9 else rf"$M={M:.3g}$ GeV"
        _record_box(ax, _map_title(ax, f"{title}\n{m_text}"))
    sm = float(np.log10(res.sm_mu_I)) if res.sm_mu_I else None
    lo, hi = float(z.min()), float(z.max())
    levels = np.arange(np.ceil(lo), np.floor(hi) + 1)
    stable_all = np.isin(res.status[ok], STABLE_KEYS)
    tri_all = None if on_curve else _sample_triangulation(xs_all, ys_all)   # all samples, any status
    regions_drawn = False
    if tri is not None:
        if colour_map:
            vmin, vmax = color_range if color_range is not None else (lo, hi)
            ax.tricontourf(tri, z, levels=np.linspace(vmin, vmax, 64), cmap=SEQ, extend="both",
                           zorder=MAP_ZORDER)
        outline_tri = tri_all if tri_all is not None else tri
        outline = ax.tricontourf(outline_tri, np.zeros(len(outline_tri.x)), levels=[-1, 1], colors="none",
                                 zorder=MAP_ZORDER)
        outline.set_edgecolor(INK)              # the outline of the sampled (reachable) region
        outline.set_linewidth(1.0)
        if tri_all is not None and stable_all.sum() > 3:   # stable samples: a green region, as on the maps
            ax.tricontourf(tri_all, stable_all.astype(float), levels=[0.5, 1.5], colors=[STABLE_GREEN],
                           zorder=SHADE_ZORDER + 0.1)
            regions_drawn = True
        if lam_meta is not None and np.isfinite(lam_meta).sum() > 3:     # metastable / unstable
            V = np.nan_to_num(lam_meta, nan=CUT_SHORT)
            vlo, vhi = float(V.min()), float(V.max())
            low = res.meta_lambda_low
            if not colour_map:
                bounds, colours = _meta_bands(vlo, vhi, res.meta_lambda, low)
                ax.tricontourf(tri, V, levels=bounds, colors=colours, zorder=SHADE_ZORDER)
            for lv, alpha, lw, fs in _meta_lines(res.meta_lambda, low):
                if lv != HIDDEN_META_LEVEL and vlo < lv < vhi:
                    line = _tri_lines(ax, tri, V, [lv], colors=META_LINE, linewidths=lw,
                                      linestyles=[META_DASH], zorder=3, alpha=alpha)
                    _halo(line, lw + 1.6, 0.9 * alpha)
                    _label_line(ax, line, rf"$\lambda(\mu_*) = {lv:g}$", placed,
                                box=META_LABEL_BOX if lv == low else None, on_line=True, fontsize=fs)
        if sm is not None and lo < sm < hi:
            cs_sm = _tri_lines(ax, tri, z, [sm], colors=INK, linewidths=SM_LINE_LW,
                               linestyles=[SM_DASH], zorder=2.2)
            _halo(cs_sm, SM_LINE_LW + 1.6, 0.7)
            _label_line(ax, cs_sm, SM_LINE_TEXT.format(sm=sm), placed)
        if levels.size:
            for lvl in levels:                  # one set per level (as clabel handles them best)
                cs = _tri_lines(ax, tri, z, [float(lvl)], colors=INK, linewidths=CONTOUR_LW)
                _halo(cs, 1.8, 0.5)
                _label_contours(ax, cs, placed=placed)
    else:                                       # one Yukawa direction: a curve, marked at integer μ_I
        order = np.argsort(x)
        xc, yc, zc = x[order], y[order], z[order]
        if stable_all.any():                    # stable part of the curve: green band
            o = np.argsort(xs_all)
            ax.plot(xs_all[o], np.where(stable_all[o], ys_all[o], np.nan), color=STABLE_GREEN, lw=9,
                    solid_capstyle="butt", zorder=1.5)
            regions_drawn = True
        if lam_meta is not None and np.isfinite(lam_meta).any():   # metastable / unstable along it
            vm = np.nan_to_num(lam_meta[order], nan=CUT_SHORT)
            low = res.meta_lambda_low
            band = np.digitize(vm, [low if low is not None else res.meta_lambda])
            for k, colour in enumerate([UNSTABLE_RED, META_YELLOW]):
                ys = np.where(band == k, yc, np.nan)
                ax.plot(xc, ys, color=colour, lw=9, solid_capstyle="butt", zorder=1.5)
        line, = ax.plot(xc, yc, color=INK, lw=1.4, zorder=2)
        _halo(line, 3.0, 0.7)
        marks = list(levels) + ([sm] if sm is not None and lo < sm < hi else [])
        for k in marks:
            i = np.nonzero(np.diff(np.sign(zc - k)))[0]
            if not i.size:
                continue
            j = i[0]
            f = (k - zc[j]) / (zc[j + 1] - zc[j])
            xk, yk = xc[j] + f * (xc[j + 1] - xc[j]), yc[j] + f * (yc[j + 1] - yc[j])
            is_sm = sm is not None and k == sm
            ax.plot([xk], [yk], marker="D" if is_sm else "o", ms=5 if is_sm else 4, color=INK, zorder=3)
            text = SM_LINE_TEXT.format(sm=sm) if is_sm else f"{k:.0f}"
            t = ax.annotate(text, (xk, yk), xytext=(8, -12) if not is_sm else (10, -22),
                            textcoords="offset points", fontsize=LINE_LABEL, color=INK, zorder=4)
            _halo(t, 2.5, 0.8)
    for key, marker in (("nonperturbative", "^"), ("stable", "o"),
                        *((k, STATUS_MARKER[k]) for k in GAUGE_NONPERT), ("failed", "x")):
        sel = ok & (res.status == key)
        if regions_drawn and key in STABLE_KEYS:
            continue                            # already drawn as the green region
        if sel.any():
            colour = STABLE_GREEN if key in STABLE_KEYS else HATCH
            ax.scatter(res.tr2[sel], res.tr4[sel] ** 0.25, marker=marker, s=12, color=colour,
                       lw=0.6 if key == "failed" else 0, zorder=2.5)
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def _tri_lines(ax, tri, z: np.ndarray, levels: list[float], **style):
    """Contour lines of z on a triangulation as a plain ContourSet, so that they are labelled
    like the traced contours of the maps (_label_contours, _label_line)."""
    from matplotlib.contour import ContourSet
    tmp = ax.tricontour(tri, z, levels=levels)
    segs = [[sg for sg in s if len(sg) > 1] for s in tmp.allsegs]
    tmp.remove()
    return ContourSet(ax, levels, segs, **style)


def _sample_triangulation(x: np.ndarray, y: np.ndarray, max_edge: float = 4.0):
    """Delaunay triangulation of the samples, without the triangles that bridge empty space.

    Coordinates are scaled to the unit box; a triangle is dropped if one of its edges is
    longer than max_edge times the median edge, so the map follows the (non-convex) shape
    of the sampled region. None if the triangulation fails.
    """
    u = (x - x.min()) / max(np.ptp(x), 1e-300)
    v = (y - y.min()) / max(np.ptp(y), 1e-300)
    try:
        tri = mtri.Triangulation(u, v)
    except (ValueError, RuntimeError):
        return None
    t = tri.triangles
    e = np.stack([np.hypot(u[t[:, a]] - u[t[:, b]], v[t[:, a]] - v[t[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))])
    longest = e.max(axis=0)
    mask = longest > max_edge * np.median(e)
    return mtri.Triangulation(x, y, triangles=t, mask=mask)
