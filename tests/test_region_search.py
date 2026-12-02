from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from higgsflow.pipeline import LEGEND, PLOT_DATA, PLOT_DATA_VERSION, replot, save_plot_data
from higgsflow.running.regions import CUTOFF_REGION
from higgsflow.running.scan import run_scan
from higgsflow.running.traces import with_root_axis, with_trace_axis
from higgsflow.settings import Numerics


class AnalyticRunner:
    numerics = Numerics(boundary_steps=10)

    def run(self, params, mass, inputs=None, sm_only=False):
        y = params.get("y", 0.1)
        lowest = 0.15 - 0.2 * np.log10(y / 0.1) - 0.04 * (np.log10(mass) - 2)
        if sm_only:
            lowest = 0.1
        stationary = not 0.24 < y < 0.58
        cutoff = mass < 640
        return SimpleNamespace(
            status="unstable" if lowest < 0 else "stable",
            stop_reason=("coupling_limit" if mass < 300 else "loop_breakdown") if cutoff else "upper_limit",
            mu_I=None, mu_stop=1e12 if cutoff else self.numerics.mu_max,
            lam_min=lowest if stationary else None, mu_min=1e10 if stationary else None,
            lam_low=lowest, matching=None, has_stationary_minimum=stationary,
            coupling=lambda name: np.array([lowest]),
        )


def test_search_refines_stability_levels_and_cutoff_polygon(tmp_path):
    scan = run_scan(AnalyticRunner(), {"y": np.geomspace(0.1, 10.0, 9), "M": np.geomspace(100, 1000, 6)},
                    meta_lambda=-0.08)
    assert scan.searched_regions
    for level in (0.0, -0.08):
        curve, = (c for c in scan.curves if c.kind == "lam_low" and c.level == level)
        assert np.allclose(np.sort(curve.M)[[0, -1]], [100, 1000])
        values = 0.15 - 0.2 * np.log10(curve.y / 0.1) - 0.04 * (np.log10(curve.M) - 2)
        assert np.max(np.abs(values - level)) < 3e-5
    # cut short (M < 640) without a stationary minimum (0.24 < y < 0.58), and λ negative
    # (above the λ = 0 line) but not below -0.08: no overlap with the stable side
    region, = (c for c in scan.curves if c.kind == CUTOFF_REGION)
    assert region.ends == ("closed", "closed")
    assert np.isclose(region.M.max(), 640.0, rtol=2e-4)
    assert np.isclose(region.y.max(), 0.58, rtol=2e-4)
    lowest = 0.15 - 0.2 * np.log10(region.y / 0.1) - 0.04 * (np.log10(region.M) - 2)
    assert lowest.max() < 1e-6
    on_edge = (np.isclose(region.M, 640.0, rtol=2e-4) | np.isclose(region.M, 100.0, rtol=1e-9)
               | np.isclose(region.y, 0.58, rtol=2e-4) | (np.abs(lowest) < 1e-6))
    assert on_edge.all()

    data = tmp_path / "example" / "data"
    data.mkdir(parents=True)
    plot_scan = with_root_axis(with_trace_axis(scan, lambda vals: (vals["y"] ** 2, vals["y"] ** 4), {}, 1e3))
    save_plot_data(data / PLOT_DATA, {
        "version": PLOT_DATA_VERSION, "theory": "example", "name": "example", "title": "example",
        "scan": plot_scan, "limits": {}, "y_label": None, "colour_map": False,
        "plot_types": ("inscale-lambdamin",),
    })
    assert replot(tmp_path) == ["example"]
    assert (tmp_path / "inscale-lambdamin-example.pdf").stat().st_size > 0
    assert (tmp_path / LEGEND).stat().st_size > 0


class WedgeRunner:
    """The dark-green region a thin wedge: cut short (λ still falling) above a rising line
    in y, and above the metastability level below a falling one; the wedge closes at M ≈ 388."""
    numerics = Numerics(boundary_steps=10)

    def run(self, params, mass, inputs=None, sm_only=False):
        y = params.get("y", 0.1)
        lowest = 0.15 - 0.2 * np.log10(y / 0.1) - 0.04 * (np.log10(mass) - 2)
        if sm_only:
            lowest = 0.1
        cutoff = y > 0.9 + 0.3 * np.log10(mass / 100)
        return SimpleNamespace(
            status="unstable" if lowest < 0 else "stable",
            stop_reason="coupling_limit" if cutoff else "upper_limit",
            mu_I=1e8 if lowest < 0 else None, mu_stop=1e12 if cutoff else self.numerics.mu_max,
            lam_min=None if cutoff else lowest, mu_min=None if cutoff else 1e10,
            lam_low=lowest, matching=None, has_stationary_minimum=not cutoff,
            coupling=lambda name: np.array([lowest]),
        )


def test_thin_cutoff_wedge_closes_at_its_tip_on_any_grid():
    tip = 100 * 10 ** brentq(lambda t: 0.9 + 0.3 * t - 10 ** (0.15 - 0.2 * t), 0, 2)
    for n in (9, 17):
        scan = run_scan(WedgeRunner(), {"y": np.geomspace(0.1, 10.0, n + 4), "M": np.geomspace(100, 1e4, n)},
                        meta_lambda=-0.08)
        region, = (c for c in scan.curves if c.kind == CUTOFF_REGION)
        assert np.isclose(region.M.max(), tip, rtol=1e-3)
        inner = region.M > 100 * (1 + 1e-9)                    # off the frame: on one of the two edges
        cut = region.y[inner] - (0.9 + 0.3 * np.log10(region.M[inner] / 100))
        meta = 0.15 - 0.2 * np.log10(region.y[inner] / 0.1) - 0.04 * (np.log10(region.M[inner]) - 2) + 0.08
        assert np.max(np.minimum(np.abs(cut), np.abs(meta))) < 1e-4
        for level in (0.0, -0.08):
            curve, = (c for c in scan.curves if c.kind == "lam_low" and c.level == level)
            values = 0.15 - 0.2 * np.log10(curve.y / 0.1) - 0.04 * (np.log10(curve.M) - 2)
            assert np.max(np.abs(values - level)) < 1e-9
