"""One-loop coefficients, threshold evolution, and the JSON plotting command."""
import csv
import json
from fractions import Fraction as F

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import HPacker
from matplotlib.path import Path as MplPath
from scipy.integrate import solve_ivp

from higgsflow.cli import main
from higgsflow.output.gauge import _stripe_overlaps
from higgsflow.running.boundary import SMInputs
from higgsflow.running.gauge import GAUGE, gauge_coefficients, one_loop_gauge_running, one_loop_overlap_keys
from higgsflow.sm_inputs import M_PLANCK
from higgsflow.theory.model import Model


def model(*fields):
    return Model.from_dict({"fields": list(fields)})


@pytest.mark.parametrize("fields, expected", [
    ([], (F(41, 6), F(-19, 6), -7)),
    (["3x(1,1,0)"], (F(41, 6), F(-19, 6), -7)),
    (["(1,2,1/2)", "(1,2,-1/2)"], (F(15, 2), F(-5, 2), -7)),
    (["3x(1,3,0)"], (F(41, 6), F(5, 6), -7)),
    (["(3,2,1/6)", "(3b,2,-1/6)"], (F(127, 18), F(-7, 6), F(-17, 3))),
    (["(8,1,0)"], (F(41, 6), F(-19, 6), -5)),
])
def test_known_coefficients(fields, expected):
    assert gauge_coefficients(model(*fields)) == expected


def test_exact_one_loop_overlap_is_decided_per_coupling_and_threshold():
    # E and T1 both add exactly 4/3 to b1, but differ for SU(2) and SU(3).
    e = one_loop_overlap_keys(model("(1,1,-1)", "(1,1,1)"), M=1e3)
    t1_model = model("(3,3,-1/3)", "(3b,3,1/3)")
    t1 = one_loop_overlap_keys(t1_model, M=1e3)
    assert e["g1"] == t1["g1"]
    assert e["g2"] != t1["g2"] and e["g3"] != t1["g3"]
    assert e["g1"] != one_loop_overlap_keys(t1_model, M=2e3)["g1"]
    assert one_loop_overlap_keys(model("(1,1,0)")) == one_loop_overlap_keys(Model())
    # Splitting a multiplicity into separate fields cannot change the key.
    assert one_loop_overlap_keys(model("2x(1,2,1/2)")) == one_loop_overlap_keys(
        model("(1,2,1/2)", "(1,2,1/2)"))


@pytest.mark.parametrize("stop", [1e10, 1e16])
def test_overlapping_curves_form_one_continuous_path_with_resolvable_stripes(stop):
    fig, ax = plt.subplots()
    try:
        x = np.geomspace(1e3, 1e16, 101)
        short = np.geomspace(1e3, stop, 51)
        ax.plot(x, np.full(x.size, 0.9), ls="--", label="SM")
        first, = ax.plot(x, np.ones(x.size), color="red", label="E")
        second, = ax.plot(short, np.full(short.size, 1.2), color="blue", label="T1")
        ax.set(xscale="log", yscale="log", xlim=(1e3, 1e16), ylim=(0.7, 1.3))
        fig.canvas.draw()
        _stripe_overlaps(ax, [first, second], ["same", "same"], [])
        striped, = [collection for collection in ax.collections
                    if collection.get_gid() == "gauge-overlap-stripes"]
        segments = striped.get_segments()
        assert len(segments) > 2
        np.testing.assert_allclose(np.vstack(segments)[:, 1], 1.1)
        assert max(segment[:, 0].max() for segment in segments) == pytest.approx(stop)
        for previous, following in zip(segments, segments[1:]):
            np.testing.assert_allclose(previous[-1], following[0], rtol=1e-13)
        # Full colour strips occupy 12 typographic points, independently of DPI.
        lengths = [np.linalg.norm(np.diff(ax.transData.transform(segment), axis=0), axis=1).sum()
                   * 72 / fig.dpi for segment in segments]
        np.testing.assert_allclose(lengths[:-1], 12, atol=1e-9)
        assert {tuple(colour) for colour in striped.get_colors()} == {(1, 0, 0, 1), (0, 0, 1, 1)}
        assert not len(first.get_xdata()) and not len(second.get_xdata())
        if stop < x[-1]:
            tail, = [collection for collection in ax.collections if collection is not striped]
            assert min(segment[:, 0].min() for segment in tail.get_segments()) >= stop * (1 - 1e-12)
            np.testing.assert_allclose(np.vstack(tail.get_segments())[:, 1], 1)
        callouts = [artist for artist in ax.artists if artist.get_gid() == "gauge-overlap-label-E-T1"]
        assert len(callouts) == 1
    finally:
        plt.close(fig)


def test_sm_solution_and_boundary():
    inputs = SMInputs(Mt=173.0, alpha_s=0.119)
    run = one_loop_gauge_running(Model(), inputs=inputs, n_points=51)
    assert run.mu[0] == 2e2
    assert run.mu[-1] == M_PLANCK
    for g, b in zip(GAUGE, (41 / 6, -19 / 6, -7)):
        g0 = inputs.couplings_at_mt()[g]
        expected = (g0**-2 - b * np.log(run.mu / inputs.Mt) / (8 * np.pi**2))**-0.5
        np.testing.assert_allclose(run.g[g], expected, rtol=1e-13)
        np.testing.assert_array_equal(run.g[g], run.sm[g])
    assert not run.stop_scales


def test_callouts_label_singles_and_groups_without_curve_or_arrow_overlap():
    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        x = np.geomspace(1e3, 1e16, 101)
        ax.plot(x, np.full(x.size, 0.9), ls="--", label="SM")
        lines = [ax.plot(x, np.full(x.size, value), label=name)[0]
                 for name, value in (("N", 1.0), ("Sigma", 1.05), ("E", 1.1), ("T1", 1.15))]
        lines += ax.plot(x, np.linspace(1.3, 1.6, x.size), label="U")
        keys = [(173.0, 0.6, ())] * 4 + [(173.0, 0.6, ((1e3, F(1)),))]
        ax.set(xscale="log", yscale="log", xlim=(x[0], x[-1]), ylim=(0.65, 1.9))
        fig.canvas.draw()
        _stripe_overlaps(ax, lines, keys, [])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [artist for artist in ax.artists if (artist.get_gid() or "").startswith("gauge-overlap-label-")]
        assert {label.get_gid() for label in labels} == {"gauge-overlap-label-SM-N-Sigma-E-T1", "gauge-overlap-label-U"}
        paths = [ax.transData.transform_path(line.get_path()) for line in ax.lines if len(line.get_xdata())]
        paths += [collection.get_transform().transform_path(path) for collection in ax.collections
                  if isinstance(collection, LineCollection) for path in collection.get_paths()]
        arrows = []
        for label in labels:
            assert isinstance(label.offsetbox, HPacker)  # even the five-model label stays on one line
            box = label.patch.get_window_extent(renderer)
            assert all(not path.intersects_bbox(box, filled=False) for path in paths)
            assert label.patch.get_facecolor() == (1, 1, 1, 0.55)
            assert label.patch.get_edgecolor()[-1] == 0
            if "SM" in label.get_gid():
                assert label.offsetbox.get_children()[0].get_text() == r"$\mathrm{SM}$"
                assert box.y1 < ax.transData.transform((1e3, 0.9))[1]
                assert label.xy[1] == pytest.approx(1.075)
            else:
                expected = np.interp(np.log(label.xy[0]), np.log(x), np.linspace(1.3, 1.6, x.size))
                assert label.xy[1] == pytest.approx(expected, rel=1e-5)
            arrow = label.arrow_patch.get_transform().transform_path(label.arrow_patch.get_path())
            stem = MplPath(arrow.vertices[:3], arrow.codes[:3])
            assert all(not stem.intersects_path(other, filled=False) for other in arrows)
            assert np.linalg.norm(arrow.vertices[2] - arrow.vertices[0]) >= 18 * fig.dpi / 72
            arrows.append(stem)
    finally:
        plt.close(fig)


def test_staggered_thresholds_against_ode():
    # A vector-like doublet at M and a fixed-mass Weyl triplet at a later scale.
    m = model("(1,2,1/2)", "(1,2,-1/2)", "X:(1,3,0)@1e5")
    run = one_loop_gauge_running(m, M=1e3, mu_max=1e10, n_points=37)
    assert run.thresholds == (1e3, 1e5)
    inputs = SMInputs()
    y = np.array([inputs.couplings_at_mt()[g] for g in GAUGE])
    edges = (inputs.Mt, 1e3, 1e5, 1e10)
    bs = ((41 / 6, -19 / 6, -7), (15 / 2, -5 / 2, -7), (15 / 2, -7 / 6, -7))
    for lo, hi, b in zip(edges, edges[1:], bs):
        sol = solve_ivp(lambda t, x, b=b: np.asarray(b) * x**3 / (16 * np.pi**2),
                        (np.log(lo), np.log(hi)), y, rtol=1e-11, atol=1e-13)
        y = sol.y[:, -1]
        idx = np.argmin(abs(run.mu - hi))
        np.testing.assert_allclose([run.g[g][idx] for g in GAUGE], y, rtol=1e-9)
    # Changing M cannot move the fixed triplet threshold.
    assert one_loop_gauge_running(m, M=2e3).thresholds == (2e3, 1e5)


def test_decoupled_and_light_fields():
    heavy = one_loop_gauge_running(model("(1,5,0)@1e30"), mu_max=1e10)
    for g in GAUGE:
        np.testing.assert_array_equal(heavy.g[g], heavy.sm[g])
    light = one_loop_gauge_running(model("(1,3,0)@150"), mu_min=100)
    inputs = SMInputs()
    i = np.argmin(abs(light.mu - inputs.Mt))
    for g in GAUGE:
        assert light.g[g][i] == pytest.approx(inputs.couplings_at_mt()[g])
    assert light.thresholds == (150.0,)
    # Below the 150 GeV threshold the triplet is absent: evolve down from M_t,
    # using b2 = -11/6 above 150 GeV and the SM b2 = -19/6 below it.
    inv = inputs.couplings_at_mt()["g2"]**-2
    inv -= (-11 / 6 * np.log(150 / inputs.Mt) - 19 / 6 * np.log(100 / 150)) / (8 * np.pi**2)
    assert light.g["g2"][0] == pytest.approx(inv**-0.5)


def test_stop_is_exact_and_independent_of_grid():
    m = model("(1,9,0)")
    a = one_loop_gauge_running(m, n_points=3)
    b = one_loop_gauge_running(m, n_points=501)
    assert a.stop_scales == b.stop_scales
    assert set(a.stop_scales) == {"g2"}
    # Check an independently calculated scale from matching at M = 1 TeV.
    inputs = SMInputs()
    inv_at_M = inputs.couplings_at_mt()["g2"]**-2 + 19 / 6 * np.log(1e3 / inputs.Mt) / (8 * np.pi**2)
    b2 = -19 / 6 + 40  # T(9) = 60; one Weyl multiplet gives (2/3)*60.
    expected = 1e3 * np.exp(8 * np.pi**2 * (inv_at_M - a.g_limit**-2) / b2)
    assert a.stop_scales["g2"] == pytest.approx(expected, rel=1e-13)
    assert a.mu[-1] == pytest.approx(expected, rel=1e-13)
    assert a.g["g2"][-1] == pytest.approx(a.g_limit)
    assert a.mu[-1] < a.mu_max
    assert a.mu[-1] == b.mu[-1]
    for g in GAUGE:
        assert np.isfinite(a.g[g]).all()
        assert a.g[g].max() <= a.g_limit * (1 + 1e-12)


@pytest.mark.parametrize("field, trigger", [("(1,1,6)", "g1"), ("(1,9,0)", "g2"),
                                           ("10x(8,1,0)", "g3")])
def test_any_gauge_coupling_stops_all_curves(field, trigger):
    run = one_loop_gauge_running(model(field), n_points=31)
    assert set(run.stop_scales) == {trigger}
    assert run.mu[-1] == run.stop_scales[trigger]
    assert run.mu[-1] < run.mu_max
    for name in GAUGE:
        assert len(run.g[name]) == len(run.mu)
        assert np.isfinite(run.g[name]).all()
        assert run.g[name][-1] <= run.g_limit * (1 + 1e-12)
    assert run.g[trigger][-1] == pytest.approx(run.g_limit)


@pytest.mark.parametrize("kwargs", [
    {"M": 0}, {"M": float("nan")}, {"mu_max": 100}, {"mu_max": float("inf")},
    {"mu_min": 0}, {"mu_min": float("nan")}, {"mu_min": 1e20},
    {"n_points": 1}, {"n_points": 3.5}, {"g_limit": 1},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        one_loop_gauge_running(Model(), **kwargs)


def test_cli_all_models_defaults_overrides_and_backup(tmp_path, monkeypatch):
    monkeypatch.setenv("HIGGSFLOW_RESULTS", str(tmp_path / "results"))
    # Gauge running must never construct the Yukawa invariants, even with mixing enabled.
    def no_yukawas(*args, **kwargs):
        raise AssertionError("gauge-only running called the Yukawa search")
    monkeypatch.setattr(Model, "yukawas", no_yukawas)
    source = tmp_path / "models.json"
    source.write_text(json.dumps({
        "name": "gauge-test",
        "defaults": {"scan": {"y": [0, 1]}, "run": {"betas": "pyrate", "plots": False},
                     "fixed": {"M": 2e3}, "numerics": {"mu_max": 1e9, "n_points": 21}},
        "models": [{"name": "doublet", "fields": ["(1,2,1/2)", "(1,2,-1/2)"]},
                   {"name": "triplet", "fields": ["(1,3,0)@1e5"],
                    "include_sm_mixing": True, "fixed": {"M": 3e3}, "sm_inputs": {"Mt": 174.0}}],
    }))
    assert main(["gauge-running", str(source), "--no-two-loop", "--no-open"]) == 0
    out = tmp_path / "results" / "gauge-test" / "gauge-running"
    summary = json.loads((out / "summary.json").read_text())
    assert [r["M_GeV"] for r in summary] == [2e3, 3e3]
    assert summary[1]["thresholds_GeV"] == [1e5]
    assert list(out.glob("*.pdf")) == [out / "gauge-running.pdf"]
    assert list(out.glob("*.png")) == [out / "gauge-running.png"]
    for label in ("doublet", "triplet"):
        assert (out / f"gauge-running-{label}.csv").stat().st_size > 100
        with (out / f"gauge-running-{label}.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        assert set(rows[0]) == {"mu_GeV", "g1", "g2", "g3", "g1_SM", "g2_SM", "g3_SM"}
        assert float(rows[-1]["mu_GeV"]) == 1e9
    assert float(rows[0]["mu_GeV"]) == 100.0
    assert all(r["mu_min_GeV"] == 100.0 for r in summary)
    assert main(["gauge-running", str(source), "--out", str(out), "--M", "4000",
                 "--mu-min", "300", "--mu-max", "1e8", "--points", "11", "--no-two-loop", "--no-open"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [r["M_GeV"] for r in summary] == [4000, 4000]
    assert summary[1]["thresholds_GeV"] == [1e5]
    assert all(r["mu_max_GeV"] == 1e8 and r["loops"] == 1 for r in summary)
    assert all(r["mu_min_GeV"] == 300.0 for r in summary)
    assert len(list((out / "backup").iterdir())) == 5
