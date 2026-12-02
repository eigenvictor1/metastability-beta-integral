"""Two-loop gauge envelopes from a scan of the new Yukawa boundary values."""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp

from ..config import RunSpec
from ..theory import couplings as cp
from .gauge import GAUGE
from .scan import _Progress, expand_links, resolve_params
from .solver import SM_COUPLINGS, Runner, RunResult

log = logging.getLogger(__name__)


@dataclass
class GaugeBand:
    """Pointwise envelope of sampled trajectories, with no extrapolation past a stop.

    curves[name] stores every coupling with shape (Yukawa samples, scales).
    A NaN marks a stopped trajectory or a coupling below its threshold.
    count records surviving gauge trajectories.
    """
    mu: np.ndarray
    y: np.ndarray
    curves: dict[str, np.ndarray]
    lower: dict[str, np.ndarray]
    upper: dict[str, np.ndarray]
    sm: dict[str, np.ndarray]
    count: np.ndarray
    runs: list[RunResult]
    params: list[dict[str, float]]
    y_parameter: str = "y"
    beta_source: str = "native"
    threshold: str = "tree"


def gauge_envelope(runs: list[RunResult], sm_run: RunResult, y: np.ndarray,
                   mu_min: float, mu_max: float, n_points: int) -> GaugeBand:
    """Interpolate every sample in log(mu), restricting it to its actual domain."""
    if len(runs) != len(y) or not runs:
        raise ValueError("one trajectory is required for each Yukawa sample")
    if not np.isfinite(mu_min) or not np.isfinite(mu_max) or not 0 < mu_min < mu_max:
        raise ValueError("scales must be finite with 0 < mu_min < mu_max")
    if n_points < 2 or int(n_points) != n_points:
        raise ValueError("n_points must be an integer of at least 2")
    for run in [*runs, sm_run]:
        if run.status == "failed" or run.message:
            raise RuntimeError(f"two-loop running failed: {run.message or run.status}")
    t0, tmax = np.log(mu_min), np.log(mu_max)
    # Include exact termination scales: a band must not extend an early-stopping
    # trajectory to the next regular grid point, or bridge over its endpoint.
    marks = [t for run in runs for t in (run.t[-1], np.log(run.M)) if t0 <= t <= tmax]
    # A sample disappears immediately after its stop, rather than tapering the
    # band across the interval to the next regular scale-grid point.
    marks += [np.nextafter(run.t[-1], np.inf) for run in runs if t0 <= run.t[-1] < tmax]
    t = np.unique(np.concatenate((np.linspace(t0, tmax, int(n_points)), marks)))

    def interpolate(run, name):
        values = run.coupling(name)
        good = np.isfinite(values)
        if not good.any():
            return np.full(t.shape, np.nan)
        return np.interp(t, run.t[good], values[good], left=np.nan, right=np.nan)

    # Keep the full coupled trajectories for companion quartic/Yukawa panels.
    names = [name for name in runs[0].couplings if all(name in run.couplings for run in runs)]
    curves = {g: np.array([interpolate(run, g) for run in runs]) for g in names}
    valid = np.logical_and.reduce([np.isfinite(curves[g]) for g in GAUGE])
    count = valid.sum(axis=0)
    lower, upper = {}, {}
    for g in names:
        curves[g][~valid] = np.nan
        present = valid & np.isfinite(curves[g])
        lo = np.min(np.where(present, curves[g], np.inf), axis=0)
        hi = np.max(np.where(present, curves[g], -np.inf), axis=0)
        lo[~present.any(axis=0)], hi[~present.any(axis=0)] = np.nan, np.nan
        lower[g], upper[g] = lo, hi
    mu = np.exp(t)
    mu[0], mu[-1] = mu_min, mu_max
    return GaugeBand(mu, np.asarray(y), curves, lower, upper,
                     {g: interpolate(sm_run, g) for g in names if g in SM_COUPLINGS}, count, runs,
                     [dict(r.params) for r in runs])


def _prepend_sm_running(runner: Runner, runs: list[RunResult], inputs, mu_min: float) -> list[RunResult]:
    """Evolve all SM couplings down from M_t and prepend the low-scale segment."""
    t0, tmin = np.log(inputs.Mt), np.log(mu_min)
    initial = inputs.couplings_at_mt()
    x0 = np.array([initial[c] for c in SM_COUPLINGS])

    def nonpert(t, x):
        return runner._margin(x, SM_COUPLINGS)
    nonpert.terminal = True
    solution = solve_ivp(runner.f_sm, (t0, tmin), x0, method="DOP853", dense_output=True,
                         events=nonpert, rtol=runner.numerics.rtol, atol=runner.numerics.atol)
    if not solution.success or solution.t_events[0].size or not np.isclose(solution.t[-1], tmin):
        raise ValueError("SM running cannot reach mu_min while remaining perturbative")
    t = np.linspace(tmin, t0, 50)
    values = solution.sol(t)
    extended = []
    for run in runs:
        prefix = np.full((len(run.couplings), len(t) - 1), np.nan)
        for i, name in enumerate(SM_COUPLINGS):
            prefix[run.couplings.index(name)] = values[i, :-1]
        extended.append(replace(run, t=np.concatenate((t[:-1], run.t)),
                                x=np.concatenate((prefix, run.x), axis=1)))
    return extended


def two_loop_gauge_running(spec: RunSpec, M: float, *, mu_min: float = 1e2,
                           mu_max: float | None = None, n_points: int | None = None,
                           y_points: int = 31, y_parameter: str = "y",
                           beta_source: str = "native", y_values: np.ndarray | None = None) -> GaugeBand:
    """Run y in [0, sqrt(4*pi)], evolving the full coupled system at two loops.

    y_parameter selects a JSON link or a specific new Yukawa. Without a 'y'
    link, the default sets all new Yukawas equal. Other parameters stay fixed.
    Yukawa values are defined at the fermion threshold M, as in the scans.
    y_values overrides the uniform scan, including a single exact benchmark.
    Each trajectory uses Runner's common perturbativity stopping condition.
    """
    from ..pipeline import build_runners, compute_steps, compute_systems

    if y_values is None and (y_points < 2 or int(y_points) != y_points):
        raise ValueError("y_points must be an integer of at least 2")
    if beta_source not in ("native", "pyrate"):
        raise ValueError("beta_source must be native or pyrate")
    if not np.isfinite(mu_min) or mu_min <= 0:
        raise ValueError("mu_min must be finite and positive")
    numerics = replace(spec.numerics,
                       mu_max=spec.numerics.mu_max if mu_max is None else mu_max,
                       n_points=spec.numerics.n_points if n_points is None else n_points)
    if not np.isfinite(M) or M <= 0 or not np.isfinite(numerics.mu_max) or numerics.mu_max <= mu_min:
        raise ValueError("M must be positive and finite, and mu_max must exceed mu_min")
    if numerics.n_points < 2 or int(numerics.n_points) != numerics.n_points:
        raise ValueError("n_points must be an integer of at least 2")
    model = spec.model
    masses = ([M] if any(f.mass is None for f in model.new_fields) else [])
    masses += [f.mass for f in model.fixed_fields]
    if model.singlet is not None:
        masses.append(model.singlet.m_S)
    if masses and mu_min < spec.inputs.Mt and min(masses) < spec.inputs.Mt:
        raise ValueError("running below M_t requires new-physics thresholds at or above M_t")
    model.check_fixed()
    new = model.new_yukawa_names()
    links = expand_links(spec.links, new)
    if y_parameter not in links and y_parameter not in new:
        if y_parameter != "y":
            raise ValueError(f"unknown Yukawa parameter {y_parameter!r}; choose a link or new Yukawa")
        links["y"] = dict.fromkeys(new, 1.0)
    # Resolve fixed values first so that the scanned parameter always wins,
    # including when a fixed alias overlaps the scanned Yukawas.
    fixed, _ = resolve_params({k: v for k, v in spec.fixed.items() if k != y_parameter}, links, M)
    targets = links.get(y_parameter, {y_parameter: 1.0})
    y = (np.linspace(0, cp.PERT_GAUGE_YUKAWA, int(y_points)) if y_values is None
         else np.asarray(y_values, dtype=float))
    if y.ndim != 1 or not y.size or not np.isfinite(y).all() or np.any((y < 0) | (y > cp.PERT_GAUGE_YUKAWA)):
        raise ValueError("Yukawa values must be a nonempty vector in [0, sqrt(4*pi)]")
    points = [{**fixed, **{name: weight * float(value) for name, weight in targets.items()}}
              for value in y]
    log.debug("%s: preparing two-loop gauge running (%d Yukawa samples)", model.namer_label(), len(y))
    systems, sm, _ = compute_systems(model, beta_source, 2)
    steps = compute_steps(model, systems, 2)
    runners, threshold = build_runners(replace(spec, loops=2, betas=beta_source, numerics=numerics),
                                       systems, sm, steps)
    runner = runners[beta_source]
    sm_run = runner.run({}, 1e30, spec.inputs, sm_only=True)
    runs, cache = [], {}
    n_runs = [0]                          # runs so far (repeated points come from the cache)
    progress = _Progress(len(y), f"{model.namer_label()}: scanning", lambda: n_runs[0])
    try:
        for value, params in zip(y, points):
            key = tuple(sorted(params.items()))
            if key not in cache:
                run = runner.run(params, M, spec.inputs)
                n_runs[0] += 1
                if run.status == "failed" or run.message:
                    raise RuntimeError(f"{model.namer_label()}: two-loop run at {y_parameter}={value:g} failed: "
                                       f"{run.message or run.status}")
                cache[key] = run
            runs.append(cache[key])
            progress.step()
    finally:
        progress.close()
    if mu_min < spec.inputs.Mt:
        sm_run, *runs = _prepend_sm_running(runner, [sm_run, *runs], spec.inputs, mu_min)
    band = gauge_envelope(runs, sm_run, y, mu_min, numerics.mu_max, numerics.n_points)
    band.params, band.y_parameter, band.beta_source, band.threshold = points, y_parameter, beta_source, threshold
    return band
