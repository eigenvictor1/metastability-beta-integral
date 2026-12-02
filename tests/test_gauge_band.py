"""Two-loop Yukawa sampling and envelopes respect every trajectory's stopping scale."""
import csv
import json

import numpy as np
import pytest

from higgsflow.cli import main
from higgsflow.config import RunSpec
from higgsflow.rge.system import BetaSystem
from higgsflow.running.gauge import GAUGE
from higgsflow.running.gauge_band import gauge_envelope, two_loop_gauge_running
from higgsflow.running.solver import Runner
from higgsflow.settings import Numerics
from higgsflow.theory import couplings as cp
from higgsflow.theory.model import Model


def systems(*, lambda_stop=False):
    """Controlled coupled ODE: two-loop gauge terms depend on the running yNL3."""
    names = ["g1", "g2", "g3", "yt", "yNL3", "lam"]
    coeffs = {name: {1: {}, 2: {}} for name in names}

    def add(name, loop, value, powers):
        coeffs[name][loop][tuple(powers.get(c, 0) for c in names)] = value

    for g, b in zip(GAUGE, (41 / 6, -19 / 6, -7)):
        add(g, 1, b, {g: 3})
        add(g, 2, -100, {g: 3, "yNL3": 2})
    if lambda_stop:
        add("lam", 1, -1000, {"yNL3": 2})
    else:
        add("yNL3", 1, 4, {"yNL3": 3})
    full = BetaSystem(names, coeffs, "test")
    return full, full.restrict(list(cp.SM_NAMES))


def runner(**kwargs):
    full, sm = systems(**kwargs)
    return Runner(full, sm, loops=2, numerics=Numerics(mu_max=1e8, n_points=201))


def test_envelope_contains_all_samples_without_extrapolation():
    rg = runner()
    ys = np.array([0.0, 2.0, cp.PERT_GAUGE_YUKAWA])
    runs = [rg.run({"yNL3": float(y)}, 1e3) for y in ys]
    band = gauge_envelope(runs, rg.run({}, 1e30, sm_only=True), ys, 200, 1e8, 71)
    assert band.mu[0] == 200 and band.mu[-1] == 1e8
    assert band.count[0] == 3 and band.count[-1] == 1
    assert runs[-1].mu_stop == pytest.approx(1e3)
    assert 1e3 < runs[1].mu_stop < 1e8
    for i, sample in enumerate(runs):
        # All three gauge curves stop at the same event, including a Yukawa event.
        beyond = np.log(band.mu) > sample.t[-1] + 1e-12
        for g in GAUGE:
            assert np.isnan(band.curves[g][i, beyond]).all()
            finite = np.isfinite(band.curves[g][i])
            assert (band.curves[g][i, finite] >= band.lower[g][finite]).all()
            assert (band.curves[g][i, finite] <= band.upper[g][finite]).all()
    mid = np.argmin(abs(band.mu - 2e3))
    assert band.count[mid] == 2
    assert band.upper["g1"][mid] > band.lower["g1"][mid]
    assert band.upper["g1"][-1] == band.lower["g1"][-1]
    first_missing = np.flatnonzero(np.isnan(band.curves["g1"][1]))[0]
    assert band.mu[first_missing] == pytest.approx(runs[1].mu_stop, rel=1e-12)


def test_scalar_nonperturbativity_stops_all_gauge_curves():
    rg = runner(lambda_stop=True)
    sample = rg.run({"yNL3": 1.0}, 1e3)
    assert sample.mu_stop < 1e8
    assert abs(sample.coupling("lam")[-1]) == pytest.approx(cp.PERT_QUARTIC)
    assert sample.coupling("yNL3")[-1] == pytest.approx(1)
    assert all(sample.coupling(g)[-1] < cp.PERT_GAUGE_YUKAWA for g in GAUGE)
    band = gauge_envelope([sample], rg.run({}, 1e30, sm_only=True), np.array([1.0]), 200, 1e8, 51)
    assert band.count[-1] == 0
    for g in GAUGE:
        assert np.isnan(band.lower[g][-1]) and np.isnan(band.upper[g][-1])


def test_matter_curves_keep_the_threshold_and_common_stop():
    rg = runner(lambda_stop=True)
    sample = rg.run({"yNL3": 1.0}, 1e3)
    band = gauge_envelope([sample], rg.run({}, 1e30, sm_only=True), np.array([1.0]), 200, 1e8, 71)
    below = band.mu < 1e3 * (1 - 1e-12)
    beyond = np.log(band.mu) > sample.t[-1] + 1e-12
    assert np.isnan(band.curves["yNL3"][0, below]).all()
    assert np.isnan(band.lower["yNL3"][below]).all()
    for name in ("lam", "yt", "yNL3"):
        assert np.isnan(band.curves[name][0, beyond]).all()
        assert np.isnan(band.lower[name][beyond]).all()
    assert np.nanmin(band.lower["lam"]) < 0
    assert set(band.sm) == set(GAUGE) | {"lam", "yt"}


def test_failed_trajectory_is_reported():
    rg = runner()
    sample = rg.run({}, 1e3)
    sample.message = "solver did not converge"
    with pytest.raises(RuntimeError, match="solver did not converge"):
        gauge_envelope([sample], rg.run({}, 1e30, sm_only=True), np.array([0.0]), 200, 1e8, 51)


@pytest.fixture
def controlled_pipeline(monkeypatch):
    """Use the real Runner with small polynomial systems instead of tensor generation."""
    from higgsflow import pipeline
    full, sm = systems()

    def compute(model, source, loops):
        assert loops == 2 and source == "native"
        return {source: full}, {source: sm}, None

    def build(spec, systems, sms, steps):
        assert spec.loops == 2
        return {"native": Runner(full, sm, loops=2, numerics=spec.numerics)}, "tree"

    monkeypatch.setattr(pipeline, "compute_systems", compute)
    monkeypatch.setattr(pipeline, "compute_steps", lambda model, systems, loops: {})
    monkeypatch.setattr(pipeline, "build_runners", build)


def test_yukawa_links_override_fixed_values_and_force_two_loops(controlled_pipeline):
    model = Model.from_dict({"fields": ["N:(1,1,0)"], "include_sm_mixing": True,
                             "exclude": ["yNL1", "yNL2"]})
    spec = RunSpec(model, {"y": np.array([0, 1])}, links={"y": {"yNL3": 0.5}},
                   fixed={"yNL3": 2.5}, loops=1, threshold="tree",
                   numerics=Numerics(mu_max=1e8, n_points=31))
    band = two_loop_gauge_running(spec, 1e3, y_points=5)
    assert band.y[0] == 0 and band.y[-1] == cp.PERT_GAUGE_YUKAWA
    assert len(band.y) == 5
    assert band.params[0]["yNL3"] == 0
    assert band.params[-1]["yNL3"] == cp.PERT_GAUGE_YUKAWA / 2
    assert spec.loops == 1 and spec.fixed["yNL3"] == 2.5


def test_cli_two_loop_band_by_default(tmp_path, controlled_pipeline):
    source = tmp_path / "models.json"
    source.write_text(json.dumps({
        "defaults": {"scan": {"y": [0, 1]}, "links": {"y": "all"},
                     "run": {"plots": False, "loops": 1, "threshold": "tree"}},
        "models": [{"name": "N", "fields": ["N:(1,1,0)"], "include_sm_mixing": True,
                    "exclude": ["yNL1", "yNL2"]}],
    }))
    out = tmp_path / "plots"
    assert main(["gauge-running", str(source), "--out", str(out), "--y-points", "3",
                 "--points", "51", "--mu-max", "1e8", "--no-open"]) == 0
    for ext in ("pdf", "png"):
        assert (out / f"gauge-running.{ext}").stat().st_size > 100
    assert (out / "gauge-running-N.csv").stat().st_size > 100
    summary = json.loads((out / "summary.json").read_text())[0]
    assert summary["mu_min_GeV"] == 100
    assert summary["two_loop"]["loops"] == 2
    assert summary["two_loop"]["y_values"] == [0, cp.PERT_GAUGE_YUKAWA / 2, cp.PERT_GAUGE_YUKAWA]
    assert summary["two_loop"]["samples"][-1]["mu_stop_GeV"] == pytest.approx(1e3)
    with (out / "gauge-running-N-two-loop.csv").open() as fh:
        envelope = list(csv.DictReader(fh))
    assert float(envelope[0]["mu_GeV"]) == 100
    assert float(envelope[-1]["mu_GeV"]) == 1e8
    assert int(envelope[-1]["active_samples"]) < 3
    with (out / "gauge-running-N-two-loop-samples.csv").open() as fh:
        samples = list(csv.DictReader(fh))
    last_sample = [r for r in samples if r["sample"] == "2"]
    assert max(float(r["mu_GeV"]) for r in last_sample) == pytest.approx(1e3)


def test_running_below_mt_preserves_boundary_values(controlled_pipeline):
    model = Model.from_dict({"fields": ["N:(1,1,0)"], "include_sm_mixing": True,
                             "exclude": ["yNL1", "yNL2"]})
    spec = RunSpec(model, {"y": np.array([0, 1])}, threshold="tree",
                   numerics=Numerics(mu_max=1e8, n_points=51))
    band = two_loop_gauge_running(spec, 1e3, mu_min=100, y_points=3)
    assert band.mu[0] == 100
    boundary = spec.inputs.couplings_at_mt()
    for g, b in zip(GAUGE, (41 / 6, -19 / 6, -7)):
        expected = (boundary[g]**-2 - b * np.log(100 / spec.inputs.Mt) / (8 * np.pi**2))**-0.5
        assert band.sm[g][0] == pytest.approx(expected, rel=1e-9)
        assert band.curves[g][0, 0] == pytest.approx(expected, rel=1e-9)
    for run in band.runs:
        i = np.argmin(abs(run.mu - spec.inputs.Mt))
        for name in cp.SM_NAMES:
            assert run.coupling(name)[i] == pytest.approx(boundary[name], rel=1e-12)
        assert np.isnan(run.coupling("yNL3")[run.mu < 1e3 * (1 - 1e-12)]).all()


@pytest.mark.parametrize("options", [{"y_points": 1}, {"y_parameter": "unknown"},
                                     {"mu_min": 0}, {"mu_max": 100}, {"beta_source": "unknown"}])
def test_invalid_scan_options(options):
    spec = RunSpec(Model(), {"y": np.array([0, 1])})
    with pytest.raises(ValueError):
        two_loop_gauge_running(spec, 1e3, **options)
