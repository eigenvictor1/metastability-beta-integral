"""Command line interface. Every command takes the same JSON file (one or many models).

    higgsflow run models/seesaw_typeI.json [--betas both] [--workers 0] [--trs | --no-trs]
    higgsflow yukawas models/seesaw_typeI.json       list the gauge-invariant Yukawas
    higgsflow gauge-running models/mixed.json [--M 1e3]   two-loop gauge curves and Yukawa bands
    higgsflow metastability models/mixed.json      combined two-loop quartic contours
    higgsflow betas models/leptons.json [--source both] [--latex out.tex]
    higgsflow install-pyrate
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import config
from .paths import short


class _Formatter(logging.Formatter):
    """Time + message; the level only for warnings and errors; records with plain=True
    (the header of each model) are written as they are."""

    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, "plain", False):
            return record.getMessage()
        self._style._fmt = ("%(asctime)s %(levelname)s: %(message)s" if record.levelno >= logging.WARNING
                            else "%(asctime)s %(message)s")
        return super().format(record)


def _setup_logging(verbose: bool):
    """Log to the terminal: INFO by default, DEBUG with -v."""
    handler = logging.StreamHandler()
    handler.setFormatter(_Formatter(datefmt="%H:%M:%S"))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=[handler])


def _study(a):
    """Load the JSON file of the command; --betas and --trs/--no-trs (if given) override every
    model's choice (--trs only where the model has trace-plot settings)."""
    study = config.load(a.file)
    if getattr(a, "betas", None):
        for e in study.entries:
            e.setdefault("run", {})["betas"] = a.betas
    if getattr(a, "trs", None) is not None:
        for e in study.entries:
            if isinstance(e.get("trs"), dict):
                e["trs"] = {**e["trs"], "enabled": a.trs}
            elif not a.trs:
                e["trs"] = False
    return study


def cmd_run(a):
    """`higgsflow run`: analyse every model of the file; prints the path of summary.csv."""
    from .study import run_study
    print(short(run_study(_study(a), workers=a.workers)))
    return 0


def cmd_replot(a):
    """`higgsflow replot`: redraw the plots from the data stored by a previous run (no running)."""
    from .pipeline import replot
    target = Path(a.target)
    settings = None
    if target.suffix == ".json":                 # a model file: its results folder, and its plot settings
        from .paths import results_root
        study = config.load(target)
        target = results_root() / study.name
        settings = {s.model.label(): s.plot_settings() for s in study.specs()}
    if not target.is_dir():
        print(f"no results folder {short(target)}")
        return 1
    drawn = replot(target, a.only, settings)
    print(f"{len(drawn)} model(s) redrawn in {short(target)}")
    return 0 if drawn else 1


def cmd_yukawas(a):
    """`higgsflow yukawas`: list the gauge-invariant Yukawa operators of each model, and warnings."""
    for spec in _study(a).specs():
        m = spec.model
        print(m.label())
        for line in m.yukawa_invariants():
            print("  " + line)
        for w in m.check():
            print("  WARNING:", w)
    return 0


def cmd_gauge_running(a):
    """`higgsflow gauge-running`: two-loop y=0 curves and Yukawa bands."""
    from .output.gauge import write_gauge_study
    study = config.load(a.file)
    folder = write_gauge_study(study, a.out, M=a.M,
                               mu_min=a.mu_min, mu_max=a.mu_max, n_points=a.points,
                               two_loop=a.two_loop, y_points=a.y_points,
                               y_parameter=a.y_parameter, beta_source=a.betas)
    print(short(folder))
    if a.open_plots:
        _open_plot(folder / "gauge-running.pdf")
    return 0


def cmd_metastability(a):
    """Draw the two-loop quartic contours of a study on one canvas."""
    from dataclasses import replace

    from .output.metastability import write_metastability_study
    from .paths import results_root
    from .study import _unique_labels

    log = logging.getLogger(__name__)
    try:
        study = config.load(a.file)
        specs = replace(study, entries=_unique_labels(study.entries)).specs()
        model_count = len(specs)
        if a.only:
            unknown = set(a.only) - {spec.model.label() for spec in specs}
            if unknown:
                raise ValueError(f"unknown model label(s): {', '.join(sorted(unknown))}")
            specs = [spec for spec in specs if spec.model.label() in a.only]
        workers = study.workers if a.workers is None else a.workers or None
        if workers is not None and workers < 1:
            raise ValueError("workers must be positive, or 0 to use all cores")
        specs = [replace(spec, workers=workers) for spec in specs]
        if len(specs) == 1:
            filename = f"metastability-{specs[0].model.label()}.pdf"
        else:
            filename = "metastability.pdf" if len(specs) == model_count else "metastability-selected.pdf"
        path = Path(a.out) if a.out else results_root() / study.name / filename
        failed = write_metastability_study(specs, path, level=a.level)
    except (OSError, ValueError) as exc:
        log.error("metastability: %s", exc)
        return 2
    if failed < len(specs):
        print(short(path))
    return int(failed > 0)


def _open_plot(path: Path) -> None:
    """Open a saved PDF in the system viewer without blocking the command."""
    import os
    import subprocess

    path = path.resolve()
    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        logging.getLogger(__name__).warning("could not open %s: %s", short(path), exc)


def cmd_betas(a):
    """`higgsflow betas`: compute (and with --source both, compare) the beta functions only.

    Prints them, or writes a LaTeX file per model with --latex. Exit code 1 if native and
    PyR@TE disagree.
    """
    from .pipeline import compute_systems
    ok = True
    for k, spec in enumerate(_study(a).specs()):
        m = spec.model
        print(f"# {m.label()}")
        systems, _, report = compute_systems(m, a.source, spec.loops)
        if report is not None:
            print(report.to_markdown())
            ok &= report.agree
        if a.latex:
            src = "native" if "native" in systems else "pyrate"
            out = Path(a.latex)
            if k:
                out = out.with_name(f"{out.stem}_{k + 1}{out.suffix}")
            out.write_text(systems[src].latex(), encoding="utf-8")
            print(f"LaTeX written to {short(out)}")
        elif report is None:
            bs = next(iter(systems.values()))
            for c in bs.couplings:
                for L in sorted(bs.coeffs[c]):
                    print(f"beta^({L})_{c} = {bs.expr(c, L)}")
    return 0 if ok else 1


def cmd_install_pyrate(a):
    """`higgsflow install-pyrate`: download the pinned PyR@TE version to ~/.higgsflow/pyrate."""
    from .pyrate.install import install_pyrate
    install_pyrate(force=a.force)
    return 0


def main(argv=None) -> int:
    """Parse the command line and dispatch to the cmd_* function; returns the exit code."""
    p = argparse.ArgumentParser(prog="higgsflow", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="analyse every model in the file")
    r.add_argument("file")
    r.add_argument("--betas", choices=["native", "pyrate", "both"], help="override for all models")
    r.add_argument("--workers", type=int, help="processes (default 3/4 of the cores; 0 = all cores)")
    r.add_argument("--trs", action=argparse.BooleanOptionalAction, default=None,
                   help="make (--trs) or skip (--no-trs) the trace plots, overriding the file")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("replot", help="redraw the plots from stored data, without running the scans")
    rp.add_argument("target", help="the model file (.json) or its results folder")
    rp.add_argument("--only", nargs="+", metavar="MODEL", help="only these models (folder names)")
    rp.set_defaults(fn=cmd_replot)

    g = sub.add_parser("gauge-running", help="plot two-loop gauge running with Yukawa bands")
    g.add_argument("file", help="the model file (.json)")
    g.add_argument("--M", type=float, help="common fermion mass in GeV (overrides fixed.M/run.M)")
    g.add_argument("--mu-min", type=float, default=1e2, help="minimum scale in GeV (default: 100)")
    g.add_argument("--mu-max", type=float, help="maximum scale in GeV (default: numerics.mu_max or 1e18)")
    g.add_argument("--points", type=int, help="scale grid size (default: numerics.n_points)")
    g.add_argument("--out", help="output folder (default: results/<run>/gauge-running)")
    g.add_argument("--open", dest="open_plots", action=argparse.BooleanOptionalAction, default=True,
                   help="open the PDFs after running (default); --no-open only saves them")
    g.add_argument("--two-loop", action=argparse.BooleanOptionalAction, default=True,
                   help="include the two-loop Yukawa band (default); --no-two-loop gives one loop only")
    g.add_argument("--y-points", type=int, default=31, help="Yukawa samples from 0 to sqrt(4*pi) (default: 31)")
    g.add_argument("--y-parameter", default="y", help="JSON link or new Yukawa to vary (default: y, or all Yukawas)")
    g.add_argument("--betas", choices=["native", "pyrate"], default="native",
                   help="two-loop beta source (default: native)")
    g.set_defaults(fn=cmd_gauge_running)

    m = sub.add_parser("metastability", help="overlay the two-loop quartic contours of a study")
    m.add_argument("file", help="the model file (.json), with a scan of M and one Yukawa parameter")
    m.add_argument("--only", nargs="+", metavar="MODEL", help="plot only these models (default: all)")
    m.add_argument("--level", type=float, default=-0.08, help="quartic contour level (default: -0.08)")
    m.add_argument("--workers", type=int, help="processes (default from model file, 0 = all cores)")
    m.add_argument("--out", help="override the default PDF path under results/<study>/")
    m.set_defaults(fn=cmd_metastability)

    y = sub.add_parser("yukawas", help="list the gauge-invariant Yukawa couplings of each model")
    y.add_argument("file")
    y.set_defaults(fn=cmd_yukawas)

    b = sub.add_parser("betas", help="compute (and compare) the beta functions only")
    b.add_argument("file")
    b.add_argument("--source", choices=["native", "pyrate", "both"], default="pyrate")
    b.add_argument("--latex")
    b.set_defaults(fn=cmd_betas)

    i = sub.add_parser("install-pyrate", help="download the pinned PyR@TE 3")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_install_pyrate)

    a = p.parse_args(argv)
    _setup_logging(a.verbose)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
