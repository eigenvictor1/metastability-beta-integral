"""Search stability and perturbativity boundaries with fresh RG trajectories."""
from __future__ import annotations

from dataclasses import dataclass

import contourpy
import numpy as np
from scipy.ndimage import binary_dilation

from .boundary import SMInputs
from .curves import Curve, scaled_grid
from .solver import QUARTIC, Runner

CUTOFF_REGION = "cutoff_region"
CUTOFF_REASONS = ("coupling_limit", "loop_breakdown")


@dataclass(frozen=True)
class RegionSearch:
    yname: str
    fixed: dict
    links: dict | None
    M_default: float
    inputs: SMInputs | None
    bound: float
    steps: int


def region_value(runner: Runner, search: RegionSearch, point: tuple[float, float]) -> tuple[float, float, bool]:
    """Return the lowest quartic, log10 scale of the minimum, and dark-green predicate."""
    from .scan import resolve_params

    mass, yukawa = 10 ** np.asarray(point)
    vals, mass = resolve_params({**search.fixed, "M": mass, search.yname: yukawa}, search.links, search.M_default)
    run = runner.run(vals, mass, search.inputs)
    if run.status == "failed" or run.stop_reason == "integration_failure" or run.lam_low is None:
        return np.nan, np.nan, False
    lowest = min(run.lam_low, run.lam_min) if run.lam_min is not None else run.lam_low
    scale = run.mu_min if run.lam_min is not None and run.lam_min <= run.lam_low else run.mu_stop
    dark = (run.stop_reason in CUTOFF_REASONS and not run.has_stationary_minimum
            and run.coupling(QUARTIC)[-1] > search.bound)
    return lowest, float(np.log10(scale)), bool(dark)


def region_edge(runner: Runner, search: RegionSearch, lower: tuple, upper: tuple,
                level: float | None, above: bool) -> tuple[np.ndarray, float]:
    """Bisect a bracket in log coordinates; retain the narrowest valid bracket."""
    lo, hi = np.array(lower), np.array(upper)
    aux = np.nan
    for _ in range(search.steps):
        mid = (lo + hi) / 2
        low, aux_mid, dark = region_value(runner, search, mid)
        if not np.isfinite(low):
            break
        aux = aux_mid
        if (dark if level is None else low > level) == above:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, aux


def _interleaved(grid: np.ndarray) -> np.ndarray:
    fine = np.empty(2 * len(grid) - 1)
    fine[::2] = grid
    fine[1::2] = (grid[1:] + grid[:-1]) / 2
    return fine


def _varying_cells(mask: np.ndarray) -> np.ndarray:
    first = mask[:-1, :-1]
    return (first != mask[1:, :-1]) | (first != mask[:-1, 1:]) | (first != mask[1:, 1:])


def _edge_key(point: np.ndarray, axes: tuple[np.ndarray, np.ndarray], values: np.ndarray,
              level: float | None) -> tuple | None:
    """Marching squares vertices lie on grid edges, or on frame nodes for filled polygons."""
    nearest = [int(np.argmin(np.abs(g - p))) for g, p in zip(axes, point)]
    on_grid = [np.isclose(g[i], p, rtol=0, atol=1e-12) for g, i, p in zip(axes, nearest, point)]
    if all(on_grid):
        return None
    moving = on_grid.index(False)
    idx = int(np.searchsorted(axes[moving], point[moving]))
    start, end = nearest.copy(), nearest.copy()
    start[moving], end[moving] = idx - 1, idx
    start, end = tuple(start), tuple(end)
    return level, start, end, bool(values[start])


def search_regions(names, grids, grid, search: RegionSearch, levels, evaluate) -> list[Curve]:
    """Probe cells near a transition, connect the refined grid, then bisect its crossings.

    The evaluate callback uses the scan's serial or parallel runner for both batches.
    """
    mass_axis = names.index("M")
    positive = grids[1 - mass_axis] > 0
    x, y = np.log10(grids[mass_axis]), np.log10(grids[1 - mass_axis][positive])

    def ordered(key):
        val = grid[key]
        return (val if mass_axis == 0 else val.T)[:, positive]

    lowest = np.fmin(ordered("lam_low"), ordered("lam_min"))
    valid = (ordered("status") != "failed") & (ordered("stop_reason") != "integration_failure")
    lowest = np.where(valid, lowest, np.nan)
    dark = (valid & np.isin(ordered("stop_reason"), CUTOFF_REASONS) & ~ordered("stationary_minimum")
            & (ordered("lambda_at_stop") > search.bound))
    changing = _varying_cells(dark) | _varying_cells(np.isfinite(lowest))
    for level in levels:
        changing |= _varying_cells(lowest > level)
    if not changing.any() and not dark.any():
        return []

    # Probe the middle and edges of transition cells and their neighbours.
    # This can resolve branches that split between original grid lines.
    x_fine, y_fine = _interleaved(x), _interleaved(y)
    shape = (len(x_fine), len(y_fine))
    probes = np.zeros(shape, dtype=bool)
    ii, jj = np.nonzero(binary_dilation(changing))
    for a in range(3):
        for b in range(3):
            probes[2 * ii + a, 2 * jj + b] = True
    probes[::2, ::2] = False
    original_x, original_y = np.arange(shape[0]) // 2, np.arange(shape[1]) // 2
    values = lowest[np.ix_(original_x, original_y)]
    flagged = dark[np.ix_(original_x, original_y)]
    indices = list(zip(*np.nonzero(probes)))
    points = [(x_fine[i], y_fine[j]) for i, j in indices]
    for (i, j), (low, _, flag) in zip(indices, evaluate("region_point", [(search, p) for p in points])):
        values[i, j], flagged[i, j] = low, flag

    axes = x_fine, y_fine
    paths = []
    edges = {}
    for level in (*levels, None):
        membership = flagged if level is None else values > level
        field = membership.astype(float)
        if level is not None:
            field[~np.isfinite(values)] = np.nan
        gen = contourpy.contour_generator(*axes, np.ma.masked_invalid(field.T),
                                          corner_mask=False, fill_type="OuterOffset")
        if level is None:
            polygons, offsets = gen.filled(0.5, 1.5)
            lines = [p[a:b] for p, off in zip(polygons, offsets) for a, b in zip(off[:-1], off[1:])]
        else:
            # ContourPy puts high values on the left. Curve expects low values on the left.
            lines = [line[::-1] for line in gen.lines(0.5)]
        for line in lines:
            keys = [_edge_key(point, axes, membership, level) for point in line]
            paths.append((level, line, keys))
            for key in keys:
                if key is not None and key not in edges:
                    lv, a, b, above = key
                    edges[key] = (search, (x_fine[a[0]], y_fine[a[1]]),
                                  (x_fine[b[0]], y_fine[b[1]]), lv, above)
    refined = dict(zip(edges, evaluate("region_edge", list(edges.values()))))
    curves = []
    for level, line, keys in paths:
        corrected = [refined[k] if k is not None else (p, np.nan) for p, k in zip(line, keys)]
        points, aux = np.array([p for p, _ in corrected]).T, np.array([a for _, a in corrected])
        ends = tuple("range" if np.any(np.isclose(p, [x[0], y[0]], rtol=0, atol=1e-10)
                                      | np.isclose(p, [x[-1], y[-1]], rtol=0, atol=1e-10))
                     else "lost" for p in (line[0], line[-1]))
        if np.array_equal(line[0], line[-1]):
            ends = ("closed", "closed")
        kind = CUTOFF_REGION if level is None else "lam_low"
        curves.append(Curve(kind, search.bound if level is None else level, 10**points[1], 10**points[0], aux, ends))
    return curves
