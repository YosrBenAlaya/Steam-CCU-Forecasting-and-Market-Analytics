"""Targeted regression tests for evaluate_production_model NaN and finiteness guards."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.steam_ccu import evaluate_production_model as eval_module


class _FakePipeline:
    def __init__(self, output: np.ndarray) -> None:
        self._output = output

    def predict(self, _features: pd.DataFrame) -> np.ndarray:
        return self._output


class EvaluateProductionModelTests(unittest.TestCase):
    def test_assign_ccu_groups_does_not_bucket_nan_into_high(self) -> None:
        groups = eval_module.assign_ccu_groups(
            np.array([0.0, 3.93, 10.0, 31.86, 31.87, np.nan])
        )
        self.assertEqual(
            groups.tolist(),
            ["Low", "Low", "Medium", "Medium", "High", "Unknown"],
        )

    def _run_main_with(self, target_values: list[float], pred_output: np.ndarray) -> None:
        dataset = pd.DataFrame(
            {
                "AppID": [1] * len(target_values),
                "Name": ["Test Game"] * len(target_values),
                "input_month": ["2024-10"] * len(target_values),
                "target_month": ["2024-11"] * len(target_values),
                "target_avg_players": target_values,
            }
        )
        fake_model = SimpleNamespace(
            model_name="Extra Trees",
            training_rows_=10,
            pipeline=_FakePipeline(pred_output),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with (
                patch.object(eval_module, "OUTPUT_DIR", root / "out"),
                patch.object(eval_module, "DATA_PATH", root / "data.csv"),
                patch.object(eval_module, "MODEL_PATH", root / "model.joblib"),
                patch.object(eval_module.pd, "read_csv", return_value=dataset),
                patch.object(
                    eval_module,
                    "chronological_split",
                    return_value={"test": dataset},
                ),
                patch.object(eval_module.joblib, "load", return_value=fake_model),
                patch.object(
                    eval_module,
                    "select_production_features",
                    return_value=pd.DataFrame({"x": [0.0] * len(target_values)}),
                ),
            ):
                eval_module.main()

    def test_main_rejects_nan_targets(self) -> None:
        with self.assertRaisesRegex(ValueError, "target values contain non-finite"):
            self._run_main_with([10.0, np.nan], np.array([1.0, 1.0]))

    def test_main_rejects_nonfinite_transformed_predictions(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-finite log1p predictions"):
            self._run_main_with([10.0], np.array([np.inf]))

    def test_main_rejects_nonfinite_inverse_predictions(self) -> None:
        with self.assertRaisesRegex(ValueError, "Inverse transformation produced non-finite"):
            self._run_main_with([10.0], np.array([1000.0]))


if __name__ == "__main__":
    unittest.main()
