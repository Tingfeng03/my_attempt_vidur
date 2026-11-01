"""Check workload selection and experiment reporting without model training."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from simulator.__main__ import main


class FixedPredictor:
    def estimate_seconds(self, batch):
        return 0.1


class CommandLineTest(unittest.TestCase):
    def test_staggered_scenario_reports_requests_metrics_and_batches(self):
        output = io.StringIO()
        with (patch("sys.argv", ["simulator", "--scenario", "staggered"]),
              patch("simulator.__main__.RandomForestPredictor", return_value=FixedPredictor()),
              redirect_stdout(output)):
            main()
        text = output.getvalue()
        self.assertIn("Completed 3 request(s)", text)
        self.assertIn("first_token_at=", text)
        self.assertIn("TTFT=", text)
        self.assertIn("requests/s", text)
        self.assertIn("output tokens/s", text)
        self.assertIn("requests=(1, 2)", text)
        self.assertIn("tokens=(1, 4)", text)

    def test_invalid_scenario_is_rejected_before_predictor_training(self):
        with (patch("sys.argv", ["simulator", "--scenario", "unknown"]),
              patch("simulator.__main__.RandomForestPredictor") as predictor,
              redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error):
            main()
        self.assertEqual(error.exception.code, 2)
        predictor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
