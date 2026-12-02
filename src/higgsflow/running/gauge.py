"""Analytic one-loop gauge running, independent of Yukawa and scalar running.

Conventions: g1 = g' (SM hypercharge, not GUT normalised), Q = T3 + Y,
and dg_i/dln(mu) = b_i g_i**3 / (16 pi**2). New fields are Weyl fermions:
delta b = (2/3) copies * (d3 d2 Y**2, d3 T2, d2 T3).
"""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from fractions import Fraction

import numpy as np

from ..sm_inputs import M_PLANCK
from ..theory import couplings as cp
from ..theory import group_theory as gt
from ..theory.fields import WeylFermion
from ..theory.model import Model
from .boundary import SMInputs

GAUGE = ("g1", "g2", "g3")
SM_B = (Fraction(41, 6), Fraction(-19, 6), Fraction(-7))


def gauge_contribution(field: WeylFermion) -> tuple[Fraction, Fraction, Fraction]:
    """Contribution of one new multiplet, including its copies, to (b1, b2, b3)."""
    weight = Fraction(2, 3) * field.copies
    d3 = gt.su3_dim(field.su3)
    return (weight * d3 * field.su2 * field.Y**2,
            weight * d3 * gt.su2_index(field.su2),
            weight * field.su2 * gt.su3_index(field.su3))


def gauge_coefficients(model: Model) -> tuple[Fraction, Fraction, Fraction]:
    """One-loop b_i with all new fermions active (a neutral scalar singlet adds zero)."""
    b = list(SM_B)
    for field in model.new_fields:
        b = [x + y for x, y in zip(b, gauge_contribution(field))]
    return b[0], b[1], b[2]


def one_loop_overlap_keys(model: Model, M: float = 1e3, inputs: SMInputs | None = None) -> dict[str, tuple]:
    """Exact one-loop identity, independently for each gauge coupling.

    The key contains its boundary value and the exact rational beta-function
    increments summed at each mass threshold. No comparison tolerance is used.
    """
    inputs = inputs or SMInputs()
    boundary = inputs.couplings_at_mt()
    shifts = {name: {} for name in GAUGE}
    for particle in model.new_fields:
        mass = float(M if particle.mass is None else particle.mass)
        for name, delta in zip(GAUGE, gauge_contribution(particle)):
            if delta:
                shifts[name][mass] = shifts[name].get(mass, Fraction(0)) + delta
    return {name: (inputs.Mt, boundary[name], tuple(sorted(shifts[name].items()))) for name in GAUGE}


@dataclass
class GaugeRunning:
    """All three couplings on a common grid ending at the first perturbativity limit.

    stop_scales records the coupling(s) triggering the common stop; empty if
    the requested mu_max was reached.
    """
    mu: np.ndarray
    g: dict[str, np.ndarray]
    sm: dict[str, np.ndarray]
    stop_scales: dict[str, float]
    thresholds: tuple[float, ...]
    g_limit: float
    mu_max: float
    overlap_keys: dict[str, tuple] = dataclass_field(default_factory=dict)
    activation_mass: float | None = None


def one_loop_gauge_running(model: Model, M: float = 1e3, inputs: SMInputs | None = None,
                           mu_max: float = M_PLANCK, n_points: int = 2000,
                           g_limit: float = cp.PERT_GAUGE_YUKAWA, *, mu_min: float = 2e2) -> GaugeRunning:
    """Run from mu_min (200 GeV) to mu_max (M_Planck), matching at each mass.

    Fields without a fixed mass enter at M; ``@mass``/``mass`` overrides M.
    Boundary couplings remain fixed at M_t; the analytic solution evolves them
    down to mu_min as well as up, including any intervening mass thresholds.
    All curves end together when the first gauge coupling reaches g_limit.
    No Yukawa search, beta tensor construction, or numerical ODE solve is needed.
    """
    inputs = inputs or SMInputs()
    if not np.isfinite(M) or M <= 0:
        raise ValueError("M must be finite and positive")
    if not np.isfinite(inputs.Mt) or inputs.Mt <= 0:
        raise ValueError("M_t must be finite and positive")
    if not np.isfinite(mu_min) or not np.isfinite(mu_max) or not 0 < mu_min < mu_max:
        raise ValueError("scales must be finite with 0 < mu_min < mu_max")
    if n_points < 2 or int(n_points) != n_points:
        raise ValueError("n_points must be an integer of at least 2")
    initial = np.array([inputs.couplings_at_mt()[g] for g in GAUGE])
    if not np.all(np.isfinite(initial) & (initial > 0)):
        raise ValueError("SM inputs must give finite positive gauge couplings at M_t")
    if not np.isfinite(g_limit) or g_limit <= 0:
        raise ValueError("g_limit must be finite and positive")

    t0, tref, tmax = np.log(mu_min), np.log(inputs.Mt), np.log(mu_max)
    masses, shifts = [], []
    for field in model.new_fields:
        mass = M if field.mass is None else field.mass
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"field {field.name}: mass must be finite and positive")
        masses.append(mass)
        shifts.append(gauge_contribution(field))
    thresholds = tuple(sorted({m for m in masses if mu_min < m < mu_max}))
    starts = np.log(masses)
    delta_b = np.asarray(shifts, dtype=float).reshape(-1, 3)
    sm_b = np.asarray(SM_B, dtype=float)

    def inverse(t, with_new):
        dt = np.asarray(t) - tref
        inv = initial**-2 - dt[..., None] * sm_b / (8 * np.pi**2)
        if with_new and len(starts):
            active_logs = (np.maximum(np.asarray(t)[..., None] - starts, 0)
                           - np.maximum(tref - starts, 0))
            inv -= active_logs @ delta_b / (8 * np.pi**2)
        return inv

    for with_new in (True, False):
        start_inv = inverse(t0, with_new)
        if not np.all(np.isfinite(start_inv) & (start_inv > g_limit**-2)):
            raise ValueError("gauge couplings at mu_min must be finite, positive, and below g_limit")

    # 1/g_i^2 is linear between thresholds. Locate the first limit crossing exactly.
    edges = np.array([t0, *np.log(thresholds), tmax])

    def stops(with_new):
        values = inverse(edges, with_new)
        found = {}
        for i, name in enumerate(GAUGE):
            crossings = np.flatnonzero(values[:, i] <= g_limit**-2)
            if len(crossings):
                k = int(crossings[0])
                frac = (values[k - 1, i] - g_limit**-2) / (values[k - 1, i] - values[k, i])
                found[name] = float(edges[k - 1] + frac * (edges[k] - edges[k - 1]))
        return found

    candidates = stops(True)
    end = min(tmax, *candidates.values()) if candidates else tmax
    stop = {g: v for g, v in candidates.items() if np.isclose(v, end, rtol=0, atol=1e-12)}
    reference = [tref] if t0 < tref < end else []
    t = np.unique(np.concatenate((np.linspace(t0, end, int(n_points)), edges[edges <= end], reference)))

    def sample(with_new):
        inv = inverse(t, with_new)
        return {name: 1 / np.sqrt(inv[:, i]) for i, name in enumerate(GAUGE)}

    mu = np.exp(t)
    mu[0], mu[-1] = mu_min, float(np.exp(end)) if stop else mu_max
    return GaugeRunning(mu, sample(True), sample(False),
                        {g: float(np.exp(v)) for g, v in stop.items()},
                        tuple(m for m in thresholds if m <= mu[-1]), g_limit, mu_max,
                        one_loop_overlap_keys(model, M, inputs), min(masses, default=float("inf")))
