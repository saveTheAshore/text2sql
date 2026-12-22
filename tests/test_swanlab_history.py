import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from posttrain.swanlab_history import ARCHIVE, import_run, metrics


class SwanLabHistoryTests(unittest.TestCase):
    def test_local_history_matches_archive(self):
        comparison = json.loads((ARCHIVE / "comparison.json").read_text())
        tracker = Mock()
        sdk = SimpleNamespace(init=Mock(return_value=tracker), Settings=Mock())
        with patch.dict("sys.modules", swanlab=sdk):
            import_run("sft-42", ARCHIVE, comparison)
        self.assertEqual(sdk.init.call_args.kwargs["mode"], "local")
        self.assertFalse(sdk.Settings.call_args.kwargs["probe"]["monitor"])
        tracker.finish.assert_called_once_with()
        self.assertEqual(tracker.log.call_count, 1338)
        for i, call in enumerate(tracker.log.call_args_list, 1):
            self.assertEqual(call.kwargs["step"], i)
            self.assertEqual("dev/ex_pct" in call.args[0], i == 1338)
        self.assertAlmostEqual(tracker.log.call_args.args[0]["dev/ex_pct"], 100 * 767 / 1032)

    def test_metric_units(self):
        values = metrics(dict(loss=.15, grad_norm=.8, targets=3, padded=5,
                              seconds=.1, elapsed=2., peak_bytes=2**30), 3e-5)
        self.assertEqual(values["memory/peak_allocated_gib"], 1)
        self.assertEqual(values["tokens/batch_including_padding"], 5)
        self.assertEqual(values["train/learning_rate"], 3e-5)
