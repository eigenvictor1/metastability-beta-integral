"""Stability and cutoff boundaries of a 2D scan, as roots in y at fixed M (Brent's method).

The same approach as the stability contours (curves.level_roots): every boundary is a sign
change, along a column of fixed M, of a continuous function of log y, and Brent's method
places it. The functions (one run gives all of them):

* the stable boundary: lowest λ, lowest λ = min(λ_low, λ_min); its region is where it is > 0.
* the metastability levels meta_lambda (and meta_lambda_low): λ_min - level, only where λ
  has a minimum before the running stops and that minimum is the lowest λ; elsewhere (λ
  lowest where the running stops: cut short while falling, or still falling at μ_max) there
  is no value, so a line ends where it meets such runs instead of running along them (e.g.
  the edge of the non-perturbative region, where the cutoff comes ever sooner).
* the dark-green (early cutoff) region: the smallest of four margins, > 0 exactly when the
  running stops below μ_max (log10 μ_max/μ_stop), λ has no stationary minimum (+1, else -1)
  and the lowest λ is negative but above the lowest level (-lowest λ, lowest λ - bound): λ
  has crossed zero but the running stopped before it could tell metastable from unstable.
  Runs below the lowest level are unstable, and runs where λ stays positive are stable or
  non-perturbative, so it overlaps neither. The margins are continuous except the stationary
  minimum one, at whose jump Brent's method converges like a bisection.

Columns: the masses of the scan grid, where the grid points give the sign of each function
at every y of the grid, so only the roots cost runs. Between two columns (a slab) the
intervals of a region are matched by overlap in y:

* one-to-one everywhere: the roots are followed into a column half-way (a prediction from
  both sides, an expanding bracket, Brent), FOLLOW_DEPTH times, so the boundaries are drawn
  through 2^FOLLOW_DEPTH - 1 extra points per slab;
* otherwise (a region starts, ends, splits or merges inside the slab): the column half-way
  is sampled at the y of the grid, SAMPLE_DEPTH times; then a region ending in the slab is
  closed where it ends, found by Brent's method along M at the middle of its interval (the
  middle re-centred a few times, for a tip that moves in y), and a gap opening in it
  likewise. A line that meets the y frame between two columns ends there (Brent along M).

The pieces of each region (one polygon per slab and matched group of intervals) are joined
by cancelling the edges they share; what is left are the outlines of the region (outer
rings anticlockwise in (log M, log y), holes clockwise). The dark-green outlines are the
cutoff_region curves; the parts of the λ-level outlines that are not frame, column sides or
edges towards failed runs are the lam_low curves (low side on the left, as Curve expects).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .boundary import SMInputs
from .curves import Curve
from .solver import QUARTIC, Runner

CUTOFF_REGION = "cutoff_region"
ROOT_XTOL = 1e-5        # root tolerance, in units of the scanned log range of the axis
COMPLETE_TOL = 1e-6     # decades below μ_max at which a run counts as complete
FOLLOW_DEPTH = 2        # extra followed columns per slab: 2^FOLLOW_DEPTH - 1
SAMPLE_DEPTH = 1        # sampled columns per slab where a region changes: 2^SAMPLE_DEPTH - 1
TIP_ITER = 6            # re-centrings of a closing tip
MIN_TOL = 1e-6          # λ_min counts as the lowest λ within this (as meta_value)
MISSED_PASSES = 200     # rounds of slabs redone with intervals their grid columns missed


@dataclass(frozen=True)
class RegionSearch:
    yname: str
    fixed: dict
    links: dict | None
    M_default: float
    inputs: SMInputs | None
    bound: float                 # the lowest level: dark green only where the lowest λ is above it
    upper_scale: float           # μ_max
    steps: int                   # bisection steps towards failed runs
    levels: tuple[float, ...] = ()
    u_range: tuple[float, float] = (0.0, 1.0)    # log10 M of the scan
    v_range: tuple[float, float] = (0.0, 1.0)    # log10 y of the scan (positive y)

    @property
    def n_functions(self) -> int:
        return len(self.levels) + 1

    @property
    def xtol_u(self) -> float:
        return ROOT_XTOL * (self.u_range[1] - self.u_range[0])

    @property
    def xtol_v(self) -> float:
        return ROOT_XTOL * (self.v_range[1] - self.v_range[0])


# -- the functions --------------------------------------------------------------------

Summary = tuple[float, float, float, float, float, bool] | None   # see run_summary


def run_summary(run) -> Summary:
    """(λ_low, λ_min, μ_min, μ_stop, λ_stop, has a stationary minimum); None for a failed run."""
    if run.status == "failed" or run.stop_reason == "integration_failure" or run.lam_low is None:
        return None
    lam_min = np.nan if run.lam_min is None else float(run.lam_min)
    mu_min = np.nan if run.mu_min is None else float(run.mu_min)
    return (float(run.lam_low), lam_min, mu_min, float(run.mu_stop),
            float(run.coupling(QUARTIC)[-1]), bool(run.has_stationary_minimum))


def margins(s: Summary, search: RegionSearch) -> np.ndarray:
    """The functions at one point: for each level, lowest λ - level (the stable boundary,
    level 0) or λ_min - level (metastability levels, only where the minimum before the stop
    is the lowest λ; NaN elsewhere); then the dark margin."""
    out = np.full(search.n_functions, np.nan)
    if s is None:
        return out
    lam_low, lam_min, _, mu_stop, _, stationary = s
    lowest = np.fmin(lam_low, lam_min)
    is_min = bool(np.isfinite(lam_min) and not lam_low < lam_min - MIN_TOL - MIN_TOL * abs(lam_min))
    out[:-1] = [lowest - lv if lv == 0 else (lam_min - lv if is_min else np.nan) for lv in search.levels]
    cut = np.log10(search.upper_scale / mu_stop) - COMPLETE_TOL
    if np.isfinite(lowest) and np.isfinite(cut):
        out[-1] = min(lowest - search.bound, -lowest, -1.0 if stationary else 1.0, cut)
    return out


def aux_of(s: Summary) -> float:
    """log10 of the limit of μ_I (Curve.aux): μ_min if λ_min is the lowest λ, else μ_stop."""
    if s is None:
        return np.nan
    lam_low, lam_min, mu_min, mu_stop, *_ = s
    lowest = np.isfinite(lam_min) and not lam_low < lam_min - MIN_TOL - MIN_TOL * abs(lam_min)
    lim = mu_min if lowest and np.isfinite(mu_min) else mu_stop
    return float(np.log10(lim)) if lim > 0 else np.nan


class _Probe:
    """The functions at (u, v) = (log10 M, log10 y); runs cached."""

    def __init__(self, runner: Runner, search: RegionSearch):
        self.runner, self.search = runner, search
        self.cache: dict[tuple[float, float], tuple[np.ndarray, float]] = {}
        self.vs: np.ndarray | None = None        # sampled log10 y of the grid columns
        self.slab: tuple[float, float] = (0.0, 0.0)   # log10 M of the grid columns of the slab
        self.missed: list[tuple[int, int, Interval]] = []   # (0: A / 1: B, region, interval)

    def __call__(self, u: float, v: float) -> tuple[np.ndarray, float]:
        key = (round(float(u), 13), round(float(v), 13))
        if key not in self.cache:
            from .scan import resolve_params
            s = self.search
            vals, mass = resolve_params({**s.fixed, "M": 10 ** u, s.yname: 10 ** v}, s.links, s.M_default)
            summ = run_summary(self.runner.run(vals, mass, s.inputs))
            self.cache[key] = (margins(summ, s), aux_of(summ))
        return self.cache[key]

    def f(self, j: int, u: float, v: float) -> float:
        return float(self(u, v)[0][j])


def _inside(x: float) -> bool:
    return bool(np.isfinite(x) and x > 0)


# -- columns --------------------------------------------------------------------------

@dataclass(frozen=True)
class End:
    """An end of an interval in a column: v, kind ('root', 'frame', 'nan', 'tip'), aux."""
    v: float
    kind: str
    aux: float = np.nan


Interval = tuple[End, End]


@dataclass
class Column:
    u: float
    vs: np.ndarray | None                  # sampled log10 y (None: a followed column)
    vals: np.ndarray | None                # functions at the samples, (len(vs), n_functions)
    intervals: dict[int, list[Interval]] = field(default_factory=dict)


def _edge(probe: _Probe, j: int, u: float, v_out: float, v_in: float) -> End:
    """The boundary between v_out (outside the region) and v_in (inside): towards a failed
    run (NaN) by bisection until the outside value is finite, then Brent's method."""
    s = probe.search
    f_out = probe.f(j, u, v_out)
    for _ in range(4 * s.steps):
        if np.isfinite(f_out) or abs(v_in - v_out) <= s.xtol_v:
            break
        mid = 0.5 * (v_out + v_in)
        fm = probe.f(j, u, mid)
        if _inside(fm):
            v_in = mid
        else:
            v_out, f_out = mid, fm
    if not np.isfinite(f_out):
        return End(0.5 * (v_out + v_in), "nan")
    if f_out == 0:
        return End(v_out, "root", probe(u, v_out)[1])

    def g(v: float) -> float:
        x = probe.f(j, u, v)
        return x if np.isfinite(x) else f_out        # failed runs count as outside

    v = brentq(g, min(v_out, v_in), max(v_out, v_in), xtol=s.xtol_v)
    return End(float(v), "root", probe(u, v)[1])


def _sample_intervals(probe: _Probe, j: int, col: Column) -> list[Interval]:
    """The intervals of region j along a sampled column: runs of samples inside, with their
    ends between samples placed by _edge (or on the frame)."""
    assert col.vs is not None and col.vals is not None
    vs, inside = col.vs, [_inside(x) for x in col.vals[:, j]]
    out, k, n = [], 0, len(vs)
    while k < n:
        if not inside[k]:
            k += 1
            continue
        a = k
        while k + 1 < n and inside[k + 1]:
            k += 1
        lo = End(vs[0], "frame") if a == 0 else _edge(probe, j, col.u, vs[a - 1], vs[a])
        hi = End(vs[-1], "frame") if k == n - 1 else _edge(probe, j, col.u, vs[k + 1], vs[k])
        out.append((lo, hi))
        k += 1
    return out


def _intervals(probe: _Probe, j: int, col: Column) -> list[Interval]:
    if j not in col.intervals:
        col.intervals[j] = _sample_intervals(probe, j, col)
    return col.intervals[j]


def _sampled_column(probe: _Probe, u: float, vs: np.ndarray) -> Column:
    return Column(u, vs, np.array([probe(u, v)[0] for v in vs]))


def _locate(probe: _Probe, j: int, u: float, v: float, step: float, upper: bool,
            limit: float | None = None) -> End | None:
    """The end of the region next to v at column u: the upper end (upper) or the lower one.
    From v inside, steps outward until outside (or the frame); from v outside, steps inward
    (towards limit) until inside. None if no end is found."""
    s = probe.search
    v0, v1 = s.v_range
    out_dir = 1.0 if upper else -1.0
    frame = v1 if upper else v0
    step = max(step, 10 * s.xtol_v)
    if _inside(probe.f(j, u, v)):
        prev = v
        for _ in range(40):
            nxt = float(np.clip(prev + out_dir * step, v0, v1))
            if not _inside(probe.f(j, u, nxt)):
                return _edge(probe, j, u, nxt, prev)
            if nxt == frame:
                return End(frame, "frame")
            prev, step = nxt, 2 * step
        return None
    stop = v1 if not upper else v0
    stop = stop if limit is None else limit
    prev = v
    for _ in range(40):
        nxt = prev - out_dir * step
        nxt = float(min(nxt, stop) if not upper else max(nxt, stop))
        if _inside(probe.f(j, u, nxt)):
            return _edge(probe, j, u, prev, nxt)
        if nxt == stop:
            return None
        prev, step = nxt, 2 * step
    return None


def column_task(runner: Runner, search: RegionSearch, u: float, vs: np.ndarray,
                summaries: list[Summary]) -> Column:
    """A grid column: the functions from the grid's runs, the intervals of every region with
    their ends placed by Brent's method (the only runs)."""
    probe = _Probe(runner, search)
    for v, s in zip(vs, summaries):
        probe.cache[(round(float(u), 13), round(float(v), 13))] = (margins(s, search), aux_of(s))
    col = Column(u, np.asarray(vs, dtype=float), np.array([margins(s, search) for s in summaries]))
    for j in range(search.n_functions):
        _intervals(probe, j, col)
    return col


# -- slabs between two columns ------------------------------------------------------

Vertex = tuple[float, float, str, float]          # (u, v, kind, aux)
Edge = tuple[Vertex, Vertex, bool]                # (from, to, column side)


def _vx(u: float, e: End) -> Vertex:
    return (float(u), float(e.v), e.kind, float(e.aux))


def _groups(A: list[Interval], B: list[Interval]) -> list[tuple[list[int], list[int]]]:
    """Intervals of two columns joined where they overlap in y: (indices in A, in B)."""
    n = len(A) + len(B)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (alo, ahi) in enumerate(A):
        for k, (blo, bhi) in enumerate(B):
            if alo.v <= bhi.v and blo.v <= ahi.v:
                parent[find(i)] = find(len(A) + k)
    groups: dict[int, tuple[list[int], list[int]]] = {}
    for i in range(n):
        a, b = groups.setdefault(find(i), ([], []))
        (a if i < len(A) else b).append(i if i < len(A) else i - len(A))
    return [(sorted(a), sorted(b)) for a, b in groups.values()]


def _follow(probe: _Probe, j: int, A: Column, B: Column, IA: list[Interval],
            IB: list[Interval], u: float) -> list[Interval] | None:
    """Intervals at u between two columns matched one to one, each end found near the
    middle of its ends at A and B; None if any end is not found."""
    out = []
    for (alo, ahi), (blo, bhi) in zip(IA, IB):
        ends = []
        for ea, eb, upper in ((alo, blo, False), (ahi, bhi, True)):
            if ea.kind == eb.kind == "frame":
                ends.append(End(ea.v, "frame"))
                continue
            guess = 0.5 * (ea.v + eb.v)
            e = _locate(probe, j, u, guess, 0.25 * abs(eb.v - ea.v), upper)
            if e is None:
                return None
            ends.append(e)
        if not ends[0].v < ends[1].v:
            return None
        out.append((ends[0], ends[1]))
    for (_, hi1), (lo2, _) in zip(out[:-1], out[1:]):
        if not hi1.v < lo2.v:
            return None
    return out


def _chord(probe: _Probe, j: int, P: Vertex, Q: Vertex, frame: float) -> list[Edge]:
    """A lower (frame = v0) or upper (frame = v1) boundary from P to Q. Where one end is on
    the frame and the other a root, the boundary meets the frame in between: found by Brent's
    method along M on the frame."""
    kinds = {P[2], Q[2]}
    if kinds != {"frame", "root"}:
        return [(P, Q, False)]
    F, R = (P, Q) if P[2] == "frame" else (Q, P)

    def g(u: float) -> float:
        x = probe.f(j, u, frame)
        return x if np.isfinite(x) else -1.0
    gf, gr = g(F[0]), g(R[0])
    if not (gf > 0 >= gr):
        return [(P, Q, False)]
    u = float(brentq(g, min(F[0], R[0]), max(F[0], R[0]), xtol=probe.search.xtol_u))
    H = (u, frame, "root", probe(u, frame)[1])
    return [(P, H, False), (H, Q, False)]


def _close(probe: _Probe, j: int, u_from: float, u_to: float, I: Interval
           ) -> tuple[float, End, End] | None:
    """Where an interval at u_from ends on its way to u_to: Brent's method along M at the
    middle of the interval, re-centred on the interval found just before that point.
    u_to is the far grid column: a narrow end can pass a column sampled half-way.
    Returns (u, lower end, upper end) just inside the end, or None (does not close)."""
    s = probe.search
    sign = 1.0 if u_to > u_from else -1.0
    lo, hi = I
    c, ua = 0.5 * (lo.v + hi.v), u_from
    if not _inside(probe.f(j, ua, c)):
        return None
    best = None
    for _ in range(TIP_ITER):
        def g(u: float, c: float = c) -> float:
            x = probe.f(j, u, c)
            return x if np.isfinite(x) else -1.0
        if g(u_to) > 0:
            u_t = u_to
            u_in = u_to
        else:
            u_t = float(brentq(g, min(ua, u_to), max(ua, u_to), xtol=s.xtol_u))
            u_in = u_t - sign * s.xtol_u
            if (u_in - ua) * sign < 0 or not _inside(probe.f(j, u_in, c)):
                u_in = u_t if _inside(probe.f(j, u_t, c)) else ua
        step = 0.25 * max(hi.v - lo.v, 0.0)
        e_lo = _locate(probe, j, u_in, c, step, upper=False)
        e_hi = _locate(probe, j, u_in, c, step, upper=True)
        if e_lo is None or e_hi is None:
            break
        best = (u_in, e_lo, e_hi)
        c_new = 0.5 * (e_lo.v + e_hi.v)
        if u_in == u_to or abs(c_new - c) <= s.xtol_v or not _inside(probe.f(j, u_in, c_new)):
            break
        c, ua, lo, hi = c_new, u_in, e_lo, e_hi
    return best


def _gap_tip(probe: _Probe, j: int, u_gap: float, u_full: float, below: End, above: End) -> Vertex:
    """The point where a gap of a region (between below and above at u_gap) closes on its
    way to u_full: Brent's method along M at the middle of the gap; half-way if the region
    is not there at u_full."""
    c = 0.5 * (below.v + above.v)

    def g(u: float) -> float:
        x = probe.f(j, u, c)
        return x if np.isfinite(x) else -1.0
    if g(u_full) > 0 >= g(u_gap):
        u = float(brentq(g, min(u_gap, u_full), max(u_gap, u_full), xtol=probe.search.xtol_u))
    else:
        u = 0.5 * (u_gap + u_full)
    return (u, c, "tip", np.nan)


def _group_edges(probe: _Probe, j: int, A: Column, B: Column, IA: list[Interval],
                 IB: list[Interval], ia: list[int], ib: list[int]) -> list[Edge]:
    """The outline of one group of intervals in a slab, anticlockwise in (u, v)."""
    v0, v1 = probe.search.v_range
    ua, ub = A.u, B.u
    edges: list[Edge] = []
    if not ib:                                   # the region ends inside the slab
        for i in ia:
            lo, hi = IA[i]
            P, Q = _vx(ua, lo), _vx(ua, hi)
            end = _close(probe, j, ua, probe.slab[1], IA[i])   # may pass a sampled column
            if end is not None and end[0] == probe.slab[1]:      # the grid column missed it
                probe.missed.append((1, j, (end[1], end[2])))
            if end is None:          # ends at the column: its side there is left as the boundary
                continue
            u_in, elo, ehi = end
            L, H = _vx(u_in, elo), _vx(u_in, ehi)
            edges += _chord(probe, j, P, L, v0) + [(L, H, False)] + _chord(probe, j, H, Q, v1)
            edges.append((Q, P, True))
        return edges
    if not ia:                                   # the region starts inside the slab
        for k in ib:
            lo, hi = IB[k]
            P, Q = _vx(ub, lo), _vx(ub, hi)
            start = _close(probe, j, ub, probe.slab[0], IB[k])
            if start is not None and start[0] == probe.slab[0]:
                probe.missed.append((0, j, (start[1], start[2])))
            if start is None:
                continue
            u_in, elo, ehi = start
            L, H = _vx(u_in, elo), _vx(u_in, ehi)
            edges += _chord(probe, j, L, P, v0) + [(P, Q, True)] + _chord(probe, j, Q, H, v1)
            edges.append((H, L, False))
        return edges
    # lower boundary, right side (with the gaps between the intervals at B), upper boundary,
    # left side (with the gaps at A)
    edges += _chord(probe, j, _vx(ua, IA[ia[0]][0]), _vx(ub, IB[ib[0]][0]), v0)
    for n, k in enumerate(ib):
        lo, hi = IB[k]
        edges.append((_vx(ub, lo), _vx(ub, hi), True))
        if n + 1 < len(ib):
            nlo = IB[ib[n + 1]][0]
            T = _gap_tip(probe, j, ub, ua, hi, nlo)
            edges += [(_vx(ub, hi), T, False), (T, _vx(ub, nlo), False)]
    edges += _chord(probe, j, _vx(ub, IB[ib[-1]][1]), _vx(ua, IA[ia[-1]][1]), v1)
    for n in range(len(ia) - 1, -1, -1):
        lo, hi = IA[ia[n]]
        edges.append((_vx(ua, hi), _vx(ua, lo), True))
        if n > 0:
            phi = IA[ia[n - 1]][1]
            T = _gap_tip(probe, j, ua, ub, phi, lo)
            edges += [(_vx(ua, lo), T, False), (T, _vx(ua, phi), False)]
    return edges


def _slab(probe: _Probe, j: int, A: Column, B: Column, follow: int, sample: int) -> list[Edge]:
    IA, IB = _intervals(probe, j, A), _intervals(probe, j, B)
    groups = _groups(IA, IB)
    simple = all(len(a) == 1 and len(b) == 1 for a, b in groups)
    um = 0.5 * (A.u + B.u)
    vs = next((c.vs for c in (A, B) if c.vs is not None), probe.vs)
    if simple and follow > 0 and groups:
        order = sorted(groups, key=lambda g: g[0][0])
        mid = _follow(probe, j, A, B, [IA[a[0]] for a, _ in order], [IB[b[0]] for _, b in order], um)
        if mid is not None:
            C = Column(um, None, None, {j: mid})
            return _slab(probe, j, A, C, follow - 1, sample) + _slab(probe, j, C, B, follow - 1, sample)
    if (not simple or (follow > 0 and groups)) and sample > 0 and vs is not None:
        C = _sampled_column(probe, um, vs)
        return _slab(probe, j, A, C, follow, sample - 1) + _slab(probe, j, C, B, follow, sample - 1)
    edges: list[Edge] = []
    for ia, ib in groups:
        edges += _group_edges(probe, j, A, B, IA, IB, ia, ib)
    return edges


def slab_task(runner: Runner, search: RegionSearch, A: Column, B: Column
              ) -> tuple[list[list[Edge]], list[tuple[int, int, Interval]]]:
    """The outline pieces of every region in the slab between two grid columns, and the
    intervals of the grid columns that their samples missed (a narrow region reaching them):
    (0 for A or 1 for B, region, interval)."""
    probe = _Probe(runner, search)
    probe.vs, probe.slab = A.vs, (A.u, B.u)
    for col in (A, B):
        if col.vs is not None and col.vals is not None:
            for v, val in zip(col.vs, col.vals):
                probe.cache.setdefault((round(float(col.u), 13), round(float(v), 13)), (val, np.nan))
    pieces = [_slab(probe, j, A, B, FOLLOW_DEPTH, SAMPLE_DEPTH) for j in range(search.n_functions)]
    return pieces, probe.missed


# -- outlines -------------------------------------------------------------------------

def _rings(edges: list[Edge]) -> list[list[Edge]]:
    """Edges shared by two pieces (in opposite directions) cancelled; the rest linked into
    closed rings."""
    key = lambda P: (P[0], P[1])                       # noqa: E731
    count: dict[tuple, list[Edge]] = {}
    for e in edges:
        k = (key(e[0]), key(e[1]))
        if k[0] == k[1]:
            continue
        rev = (k[1], k[0])
        if count.get(rev):
            count[rev].pop()
        else:
            count.setdefault(k, []).append(e)
    left = [e for es in count.values() for e in es]
    starts: dict[tuple, list[Edge]] = {}
    for e in left:
        starts.setdefault(key(e[0]), []).append(e)
    rings, used = [], set()
    for e in left:
        if id(e) in used:
            continue
        ring: list[Edge] = []
        cur: Edge | None = e
        while cur is not None and id(cur) not in used:
            used.add(id(cur))
            ring.append(cur)
            nxt = [x for x in starts.get(key(cur[1]), []) if id(x) not in used]
            cur = nxt[0] if nxt else None
        rings.append(ring)
    return rings


def _is_line(e: Edge, u_frame: tuple[float, float]) -> bool:
    """Part of a level curve: between roots (or tips), not a side on the first or last column
    (a side left on an inner column is where the region ends exactly there)."""
    on_frame = e[2] and min(abs(e[0][0] - u) for u in u_frame) == 0
    return not on_frame and e[0][2] in ("root", "tip") and e[1][2] in ("root", "tip")


def _curve(kind: str, level: float, pts: list[Vertex], ends: tuple[str, str]) -> Curve:
    u = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts])
    return Curve(kind, level, 10 ** v, 10 ** u, np.array([p[3] for p in pts]), ends)


def outline_curves(search: RegionSearch, pieces: list[list[list[Edge]]]) -> list[Curve]:
    """The lam_low curves of every level and the cutoff_region outlines from the slab pieces."""
    u0, u1 = search.u_range
    v0, v1 = search.v_range
    tol = 10 * max(search.xtol_u, search.xtol_v)

    def end(P: Vertex) -> str:
        on = min(abs(P[0] - u0), abs(P[0] - u1)) <= tol or min(abs(P[1] - v0), abs(P[1] - v1)) <= tol
        return "range" if on else "lost"

    curves = []
    for j in range(search.n_functions):
        rings = _rings([e for slab in pieces for e in slab[j]])
        if j == search.n_functions - 1:
            for ring in rings:
                pts = [e[0] for e in ring] + [ring[0][0]]
                if len(pts) > 3:
                    curves.append(_curve(CUTOFF_REGION, search.bound, pts, ("closed", "closed")))
            continue
        level = search.levels[j]
        for ring in rings:
            flags = [_is_line(e, search.u_range) for e in ring]
            if all(flags):
                pts = [e[0] for e in ring] + [ring[0][0]]
                curves.append(_curve("lam_low", level, pts[::-1], ("closed", "closed")))
                continue
            k = flags.index(False)
            ring, flags = ring[k:] + ring[:k], flags[k:] + flags[:k]
            run: list[Edge] = []
            for n, ok in enumerate(flags + [False]):
                if ok:
                    run.append(ring[n])
                    continue
                if run:
                    pts = ([r[0] for r in run] + [run[-1][1]])[::-1]   # low side on the left
                    curves.append(_curve("lam_low", level, pts, (end(pts[0]), end(pts[-1]))))
                run = []
    return curves


# -- the search -----------------------------------------------------------------------

def search_regions(names, grids, grid, search: RegionSearch, levels, evaluate) -> list[Curve]:
    """The boundaries of the λ levels and the dark-green region of a 2D scan over M and a
    Yukawa parameter (see the module docstring). grid: the scan's per-point arrays, including
    the run summaries (grid['summary']). evaluate(kind, tasks): runs 'region_column' or
    'region_slab' tasks, serially or in the scan's worker pool, results in order."""
    mass_axis = names.index("M")
    y_all = grids[1 - mass_axis]
    positive = y_all > 0
    u = np.log10(grids[mass_axis])
    v = np.log10(y_all[positive])
    summ = grid["summary"] if mass_axis == 0 else grid["summary"].T
    summ = summ[:, positive]
    search = RegionSearch(search.yname, search.fixed, search.links, search.M_default, search.inputs,
                          search.bound, search.upper_scale, search.steps, tuple(levels),
                          (float(u[0]), float(u[-1])), (float(v[0]), float(v[-1])))
    columns = evaluate("region_column", [(search, float(u[i]), v, list(summ[i])) for i in range(len(u))])
    pieces: list = [None] * (len(columns) - 1)
    dirty = set(range(len(pieces)))
    for _ in range(MISSED_PASSES):
        if not dirty:
            break
        todo = sorted(dirty)
        results = evaluate("region_slab", [(search, columns[k], columns[k + 1]) for k in todo])
        dirty = set()
        for k, (piece, missed) in zip(todo, results):
            pieces[k] = piece
            for side, j, (lo, hi) in missed:
                c = k + side
                ivs = columns[c].intervals[j]
                if lo.v < hi.v and not any(a.v <= hi.v and lo.v <= b.v for a, b in ivs):
                    columns[c].intervals[j] = sorted(ivs + [(lo, hi)], key=lambda iv: iv[0].v)
                    dirty |= {k2 for k2 in (c - 1, c) if 0 <= k2 < len(pieces)}
    return outline_curves(search, pieces)
