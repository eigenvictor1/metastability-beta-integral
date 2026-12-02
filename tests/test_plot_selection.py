"""Plot selection defaults and opt-in behavior, without running a scan."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from higgsflow import config
from higgsflow.pipeline import draw_plots


class PlotSelectionTests(unittest.TestCase):
    def data(self):
        return {"theory": "example", "name": "example", "title": "example",
                "runs": [], "sm_run": None, "overlay_runs": [], "scan": None,
                "overlay": None, "samples": object(), "limits": {},
                "y_label": None, "colour_map": False}

    def test_default_and_explicit_selection(self):
        for selected in (None, config.PLOT_TYPES, ("running",), ()):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as folder:
                data = self.data()
                if selected is not None:
                    data["plot_types"] = selected
                expected = config.DEFAULT_PLOT_TYPES if selected is None else selected
                with patch("higgsflow.output.plots.plot_instability") as maps, \
                     patch("higgsflow.output.plots.plot_running") as running, \
                     patch("higgsflow.output.plots.plot_traces") as traces:
                    draw_plots(Path(folder), data)
                self.assertEqual(running.call_count, int("running" in expected))
                self.assertEqual(traces.call_count, int("inscale-trs" in expected))
                actual = {call.args[0].name for call in maps.call_args_list}
                self.assertEqual(actual, {f"{name}-example.pdf" for name in expected
                                          if name in ("inscale", "inscale-min", "inscale-lambdamin")})

    def test_only_selected_outputs_are_backed_up(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            optional = root / "running-example.pdf"
            default = root / "inscale-lambdamin-example.pdf"
            optional.write_text("optional")
            default.write_text("default")
            with patch("higgsflow.output.plots.plot_instability"):
                draw_plots(root, self.data())
            self.assertTrue(optional.exists())
            self.assertFalse(default.exists())
            self.assertEqual(len(list((root / "backup").glob("*.pdf"))), 1)

    def test_config_settings_and_validation(self):
        spec = config.spec_from_dict({})
        self.assertEqual(spec.plot_types, ("inscale-lambdamin",))
        spec = config.spec_from_dict({"run": {"plot_types": ["running", "inscale-lambdamin"]}})
        self.assertEqual(spec.plot_settings()["plot_types"], ("running", "inscale-lambdamin"))
        self.assertEqual(spec.record()["plot_types"], ["running", "inscale-lambdamin"])
        for invalid in ("running", ["unknown"], None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config.spec_from_dict({"run": {"plot_types": invalid}})


if __name__ == "__main__":
    unittest.main()
