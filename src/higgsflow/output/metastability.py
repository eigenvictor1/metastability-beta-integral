"""Standalone two-loop contour of the lowest Higgs quartic."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullLocator

from ..config import RunSpec
from ..paths import short
from ..pipeline import betas_text, build_runners, compute_steps, compute_systems, fixed_text
from ..running.curves import Curve
from ..running.scan import resolve_params, run_quartic_contour
from ..running.traces import TR4R, YukawaTraces
from ..settings import PLOT_DPI
from ..study import EXPECTED_ERRORS, _header, _report
from ..theory.model import Model, latex_symbol
from .gauge import MODEL_COLOURS, RUNNING_PLOT_RC
from .plots import INK, SERIES, _style, plt, pretty

log = logging.getLogger(__name__)


@dataclass
class _Contour:
    model: Model
    curves: list[Curve]
    xlim: tuple[float, float]
    ylim: tuple[float, float]


def plot_metastability(spec: RunSpec, path: str | Path, *, level: float = -0.08) -> list[Curve]:
    """Draw the contour for one theory and return its connected curves.

    The spec must scan M and one Yukawa parameter or link. Each returned curve has
    M in GeV, y in the new-Yukawa trace norm, and aux = log10(mu_* / GeV).
    """
    contour = _compute_contour(replace(spec, loops=2, betas="native"), level)
    _draw_contours([contour], Path(path), level)
    return contour.curves


def write_metastability_study(specs: list[RunSpec], path: Path, *, level: float = -0.08) -> int:
    """Write one figure for the selected models and return the number of failed models."""
    specs = [replace(spec, loops=2, betas="native") for spec in specs]
    log.info("results folder: %s", short(path.parent))
    for line in dict.fromkeys(betas_text(spec) for spec in specs):
        log.info("%s", line)
    log.info("metastability contour: lambda(mu_*) = %g", level)

    contours = []
    for i, spec in enumerate(specs, 1):
        started = time.monotonic()
        model = spec.model
        label = model.label()
        _header(i, len(specs), label)
        row: dict = {"index": i, "label": label}
        try:
            log.info("Yukawa couplings: %s", "; ".join(model.yukawa_invariants()))
            for line in fixed_text(model):
                log.info("%s", line)
            contour = _compute_contour(spec, level)
        except EXPECTED_ERRORS as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        else:
            contours.append(contour)
            if not contour.curves:
                log.info("no contour resolved in the scan range")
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
                                 spec.links, spec.inputs, level, spec.workers, label=model.label())
    curves = [replace(curve, y=np.array([trace_norm(y) for y in curve.y])) for curve in curves]
    return _Contour(model, curves, (float(masses[0]), float(masses[-1])),
                    (float(y_limits[0]), float(y_limits[-1])))


def _draw_contours(contours: list[_Contour], path: Path, level: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xlim = min(c.xlim[0] for c in contours), max(c.xlim[1] for c in contours)
    ylim = min(c.ylim[0] for c in contours), max(c.ylim[1] for c in contours)
    combined = len(contours) > 1
    level_label = rf"$\lambda(\mu_*)={level:g}$"
    with plt.rc_context(RUNNING_PLOT_RC):
        fig, ax = plt.subplots(figsize=(8, 5) if combined else (6, 4), layout="constrained")
        try:
            ax.set(xscale="log", yscale="log", xlim=xlim, ylim=ylim)
            ax.xaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 4, 6, 8)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlabel(pretty("M"), color=INK, fontsize=14)
            ax.set_ylabel(pretty(TR4R), color=INK, fontsize=14)
            _style(ax)
            ax.tick_params(labelsize=12)
            for i, contour in enumerate(contours):
                name = contour.model.label()
                colour = MODEL_COLOURS.get(name, SERIES[i % len(SERIES)])
                label = (rf"${latex_symbol(name)}$" if name in MODEL_COLOURS else name) if combined else level_label
                x0, x1 = contour.xlim
                y0, y1 = contour.ylim
                # The tracer may extend slightly past its own grid limits.
                clip = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData)
                for j, curve in enumerate(contour.curves):
                    line, = ax.plot(curve.M, curve.y, label=label if j == 0 else None,
                                    color=colour, lw=2, zorder=4)
                    line.set_clip_path(clip)
            heading = "2-loop metastability contours" if combined else "2-loop metastability contour"
            title_style = {"color": INK, "fontsize": 16, "fontfamily": "DejaVu Serif", "fontweight": "bold"}
            if combined:
                fig.suptitle(heading, x=0.1, ha="left", **title_style)
            else:
                ax.set_title(heading, loc="left", **title_style)
                ax.set_title(contours[0].model.latex_title(), loc="right", color=INK, fontsize=12)
            if not ax.lines:
                ax.text(0.5, 0.5, f"No contour resolved for {level_label}", ha="center",
                        va="center", transform=ax.transAxes, color=INK, fontsize=12)
            elif combined:
                ax.legend(title=level_label, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                          ncol=min(5, len(ax.get_legend_handles_labels()[1])), frameon=False,
                          labelcolor=INK, fontsize=12)
            else:
                ax.legend(loc="best", frameon=False, labelcolor=INK, fontsize=12)
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.08)
        finally:
            plt.close(fig)
