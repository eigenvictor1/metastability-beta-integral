"""Running of the gauge couplings g1 (= g', SM normalisation), g2 and g3 for each new
multiplet of models/mixed.json (the multiplets of Table 2), against the SM.

All new fermions at M (default 1 TeV), new Yukawas set to zero (they barely affect the gauge
running), one-loop threshold matching at M as in the scans. A curve ends where the running
stops (a coupling reaches its perturbativity limit or the gauge loop expansion breaks
down; marked ×), otherwise at M_Pl.

    python3 examples/plot_gauge_running.py [--M 1e3] [--out results/gauge_running]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from higgsflow.rge.engine import compute_betas
from higgsflow.running.solver import Runner
from higgsflow.running.threshold import ThresholdMatching
from higgsflow.sm_inputs import M_PLANCK
from higgsflow.theory import couplings as cp
from higgsflow.theory.model import Model

matplotlib.rcParams.update({"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                            "axes.formatter.use_mathtext": True})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# categorical slots in fixed order (validated palette, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GAUGE = [("g1", r"$g_1$"), ("g2", r"$g_2$"), ("g3", r"$g_3$")]
ROOT = Path(__file__).resolve().parents[1]
MU_MAX = M_PLANCK


def run(model: Model | None, M: float):
    """One run with the new Yukawas at zero; returns (μ, {g: values}, status)."""
    sm = compute_betas(Model())
    if model is None:
        r = Runner(sm, sm).run({}, 1e30, sm_only=True)
    else:
        r = Runner(compute_betas(model), sm, threshold=ThresholdMatching(model)).run({}, M)
    return r.mu, {g: r.coupling(g) for g, _ in GAUGE}, r.status


CAP = 1.25     # a panel whose curves mostly stay below this is cut here; poles leave the top


def _cap(ax, curves) -> None:
    """Cut the panel at CAP when only a few curves (Landau poles) go above it, so that the
    others stay readable; mark where each leaves, with the multiplet and its last value."""
    high = [c for c in curves if c[1].max() > CAP]
    if not high or len(high) == len(curves):
        return
    ax.set_ylim(top=CAP)
    for k, (mu, g, col, m) in enumerate(high):
        i = int(np.argmax(g > CAP))
        ax.text(0.40, 0.95 - 0.07 * k,
                rf"${m.namer_latex_title().strip('$').split(':')[0]}$ off scale: "
                rf"{g[-1]:.2g} at $\mu$ = {mu[-1]:.1e} GeV",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=col,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--M", type=float, default=1e3, help="mass of the new fermions (GeV)")
    ap.add_argument("--models", default=str(ROOT / "models" / "mixed.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "gauge_running"))
    a = ap.parse_args()
    cfg = json.loads(Path(a.models).read_text())
    models = [Model.from_dict(m) for m in cfg["models"]]
    rows = [("colourless", [m for m in models if all(f.su3 == (0, 0) for f in m.new_fields)]),
            ("coloured", [m for m in models if any(f.su3 != (0, 0) for f in m.new_fields)])]
    mu_sm, g_sm, _ = run(None, a.M)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.6 * len(rows)), sharex=True, squeeze=False)
    table = [["model", "status_of_lambda", "mu_stop_GeV"] + [f"{g}_at_stop" for g, _ in GAUGE]]
    curves: dict[int, list] = {}
    for (title, ms), ax_row in zip(rows, axes):
        for k, m in enumerate(ms):
            mu, g, status = run(m, a.M)
            col = SERIES[k % len(SERIES)]
            for (name, _), ax in zip(GAUGE, ax_row):
                ok = np.isfinite(g[name])
                curves.setdefault(id(ax), []).append((mu[ok], g[name][ok], col, m))
                ax.plot(mu[ok], g[name][ok], color=col, lw=2, label=f"${m.namer_latex_title().strip('$')}$"
                        if hasattr(m, "namer_latex_title") else m.name)
                if mu[-1] < 0.99 * MU_MAX:                     # running stopped before M_Pl
                    ax.plot(mu[ok][-1], g[name][ok][-1], "x", color=col, ms=6, mew=2)
            table.append([m.name, status, f"{mu[-1]:.4g}"] + [f"{g[n][np.isfinite(g[n])][-1]:.4g}" for n, _ in GAUGE])
        for (name, lab), ax in zip(GAUGE, ax_row):
            ax.plot(mu_sm, g_sm[name], color=INK, lw=1.5, ls="--", label="SM")
            ax.axvline(a.M, color=INK2, lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_ylabel(lab, color=INK)
            ax.grid(color=GRID, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{lab}, {title} multiplets", color=INK, fontsize=10, loc="left")
            _cap(ax, curves.get(id(ax), []))
        ax_row[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel(r"$\mu$ [GeV]", color=INK)
    fig.suptitle(rf"Gauge couplings with the new multiplets at $M = 10^{{{np.log10(a.M):.3g}}}$ GeV (new Yukawas $= 0$); "
                 r"$\times$: running stops", color=INK, fontsize=11)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"gauge_running_M{a.M:.0e}.{ext}", dpi=200)
    (out / f"gauge_running_M{a.M:.0e}.csv").write_text("\n".join(",".join(r) for r in table) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
