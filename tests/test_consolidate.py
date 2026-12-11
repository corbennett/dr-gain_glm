import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

from gain_glm.consolidate import consolidate, main


def unit(p_value, curve, shifts=None, gates=True):
    perm = {
        "kind": "gain", "method": "labels" if shifts is None else "shift",
        "n_unique_shifts": len(curve), "n_null": len(curve) - 1, "p_value": p_value,
        "observed_delta_r2": curve[0], "observed_delta_r2_pooled": curve[0],
        "reduced_r2_per_fold": [0.1, 0.2], "reduced_r2_pooled": 0.15,
        "reduced_converged_per_fold": None, "eligible_trials": [0, 1, 2],
        "valid_trials": [0, 1, 2], "omitted_trials": [], "delta_r2_pooled_per_shift": curve,
        "shifts": shifts,
    }  # fmt: skip
    u = {
        "model": "default", "train_r2": 0.3, "cv_r2": 0.2, "cv_r2_pooled": 0.21,
        "cv_split": "groups", "n_iter": 5, "converged": True, "final_converged": True,
        "cv_converged": True, "intercept": 0.5, "cv_r2_per_fold": [0.1, 0.3],
        "cv_held_out_groups": [0, 1], "n_iter_per_fold": [4, 6], "cv_converged_per_fold": [True, True],
        "final_convergence": {"relative_mse_change": 0.0, "relative_prediction_change": 0.0,
                              "relative_gain_change": 0.0, "max_abs_gain_change": 0.0},
        "kernels": {"is_vis_target": [1.0, 0.5]},
        "gain_table": {"is_vis_target": {"offset": 2.0, "context": 0.25}},
        "dropouts": {"early_stim_context_gain": {
            "predictors": [], "gains": [], "gain_terms": [["context", "is_vis_target"]],
            "refit": "gains", "permutation_test": True, "reduced_r2": 0.1,
            "reduced_r2_per_fold": [0.1, 0.1], "reduced_r2_pooled": 0.1, "delta_r2": 0.01,
            "delta_r2_per_fold": [0.01, 0.01], "delta_r2_pooled": 0.01, "metric_converged": True,
            "metric_converged_per_fold": [True, True], "reduced_converged_per_fold": None,
            "permutation": perm}},
    }  # fmt: skip
    if gates:
        w = {"window": [0, 0.1], "n_trials": 40, "n_spikes": 120.0, "response_p": 0.001,
             "response_p_per_stimulus": {"is_vis_target": 0.00025, "is_aud_target": None},
             "evoked_hz_per_stimulus": {"is_vis_target": 12.0, "is_aud_target": None},
             "responsive": True, "gate": True}  # fmt: skip
        u["response_gates"] = {"n_spikes_baseline": 300.0, "early": w}
    return u


def write_session(directory, sid, units, nwb_path=None):
    payload = {"session_id": sid, "model": "default", "dt": 0.025, "fit_window": [-1, 1],
               "fit_events": [], "use_instruction_trials": False,
               "null": {"method": "random-blocks", "n_null": 3, "seed": 7},
               "response_gates": {"min_spikes": 50}, "runtime_seconds": 1.5,
               "session_summary": {"n_trials": 500, "n_fit_rows": 100},
               "settings": {"qc_column": "is_qc_pass", "qc_filter": None, "unit_limit": None},
               "units": units}  # fmt: skip
    if nwb_path:
        payload["provenance"] = {"nwb_path": nwb_path, "datacube_version": "v0.0.305",
                                 "gain_glm": {"commit": "abc", "dirty": False},
                                 "packages": {"lazynwb": "1.0.0"}}  # fmt: skip
    (Path(directory) / f"{sid}.json").write_text(json.dumps(payload))


class ConsolidateTests(unittest.TestCase):
    def test_tables_statuses_and_metadata(self):
        with (
            tempfile.TemporaryDirectory() as fits,
            tempfile.TemporaryDirectory() as out,
        ):
            write_session(fits, "100_2024-01-01", {
                "100_2024-01-01_A-1": unit(0.25, [0.02, 0.01, None, 0.03]),
                "100_2024-01-01_A-2": unit(0.75, [0.0, 0.01, 0.02, 0.03], gates=False),
            }, nwb_path="s3://b/nwb/v0.0.305/100_2024-01-01.nwb")  # fmt: skip
            write_session(fits, "200_2024-01-02", {
                "200_2024-01-02_B-1": unit(0.5, [0.1, 0.2, 0.0], shifts=[0, 1, -1]),
            })  # fmt: skip
            rows = [{"session_id": s, "session_type": "naive", "is_behavior_pass": s != "400_x",
                     "nwb_path": f"s3://b/{s}.nwb"}
                    for s in ("100_2024-01-01", "200_2024-01-02", "300_x", "400_x")]  # fmt: skip
            (Path(fits) / "run_params.json").write_text(json.dumps({"sessions": rows}))
            (Path(fits) / "run_status.jsonl").write_text(
                json.dumps(
                    {
                        "session_id": "300_x",
                        "status": "failed",
                        "error": "no eye tracking",
                    }
                )
                + "\n"
            )
            meta = {
                "s3://b/nwb/v0.0.305/100_2024-01-01.nwb": pl.DataFrame(
                    {"unit_id": ["100_2024-01-01_A-1", "100_2024-01-01_A-2"],
                     "structure": ["SCig", "MOs"], "activity_drift": [0.05, 0.15]}),
                "s3://b/200_2024-01-02.nwb": pl.DataFrame(
                    {"unit_id": ["200_2024-01-02_B-1"], "structure": ["SCiw"], "activity_drift": [0.1]}),
            }  # fmt: skip
            with mock.patch(
                "gain_glm.dynamic_routing.unit_metadata",
                side_effect=lambda p, c: meta[p],
            ) as read:
                paths = consolidate(
                    fits, out, unit_metadata=True, workers=1, scalars_csv=True
                )
            units = pl.read_parquet(paths["units"])
            nulls = pl.read_parquet(paths["nulls"])
            sessions = pl.read_csv(paths["sessions"])
            self.assertTrue(paths["scalars"].exists())
            axes = json.loads(paths["kernel_axes"].read_text())
        # metadata read from the recorded NWB path, else from the launcher's
        self.assertEqual(sorted(c.args[0] for c in read.call_args_list), sorted(meta))
        self.assertEqual(units.height, 3)
        self.assertEqual(units["area"].to_list(), ["SCm", "MOs", "SCm"])
        self.assertEqual(units["subject_id"].to_list(), [100, 100, 200])
        self.assertEqual(units["session_type"].unique().to_list(), ["naive"])
        a1 = units.row(0, named=True)
        self.assertEqual(a1["kernel_is_vis_target"], [1.0, 0.5])
        self.assertEqual(a1["gain_is_vis_target_context"], 0.25)
        self.assertEqual(
            a1["early_stim_context_gain_dropout_permutation_p_value"], 0.25
        )
        self.assertTrue(
            a1["early_stim_context_gain_dropout_permutation_p_value_significant"]
            is False
        )
        self.assertAlmostEqual(
            a1[
                "early_stim_context_gain_dropout_permutation_null_median_delta_r2_pooled"
            ],
            0.02,
        )
        self.assertEqual(
            a1["early_stim_context_gain_dropout_permutation_n_eligible_trials"], 3
        )
        self.assertTrue(a1["early_response_gate"])
        self.assertEqual(a1["early_response_p_is_vis_target"], 0.00025)
        self.assertIsNone(a1["early_response_p_is_aud_target"])
        self.assertIsNone(units.row(1, named=True)["early_response_gate"])
        curve = nulls.row(0, named=True)[
            "early_stim_context_gain_dropout_permutation_delta_r2_pooled_per_label"
        ]
        self.assertEqual(curve[:2], [0.02, 0.01])
        self.assertNotEqual(curve[2], curve[2])  # None -> NaN
        self.assertEqual(
            nulls.row(2, named=True)[
                "early_stim_context_gain_dropout_permutation_shifts"
            ],
            [0, 1, -1],
        )
        status = dict(zip(sessions["session_id"], sessions["status"]))
        self.assertEqual(status, {"100_2024-01-01": "fit", "200_2024-01-02": "fit",
                                  "300_x": "failed", "400_x": "missing"})  # fmt: skip
        failed = sessions.filter(pl.col("session_id") == "300_x").row(0, named=True)
        self.assertEqual(failed["error"], "no eye tracking")
        first = sessions.row(0, named=True)
        self.assertEqual(
            (first["n_trials"], first["gain_glm_commit"], first["lazynwb"]),
            (500, "abc", "1.0.0"),
        )
        self.assertEqual(
            axes["default"]["predictors"]["is_vis_target"]["lag_bin_start_s"],
            [0.0, 0.025, 0.05, 0.075],
        )

    def test_cli_and_missing_outputs(self):
        with (
            tempfile.TemporaryDirectory() as fits,
            tempfile.TemporaryDirectory() as out,
        ):
            with self.assertRaises(FileNotFoundError):
                consolidate(fits, out, workers=1)
            write_session(
                fits, "100_2024-01-01", {"100_2024-01-01_A-1": unit(0.25, [0.0, 0.1])}
            )
            with mock.patch("builtins.print"):
                main(["--fit-dir", fits, "--output-dir", out, "--workers", "1"])
            units = pl.read_parquet(Path(out) / "gain_glm_units.parquet")
        self.assertEqual(units.height, 1)
        self.assertNotIn("area", units.columns)
        with (
            tempfile.TemporaryDirectory() as fits,
            tempfile.TemporaryDirectory() as out,
        ):
            write_session(
                fits, "100_2024-01-01", {"100_2024-01-01_A-1": unit(0.25, [0.0, 0.1])}
            )
            with self.assertRaisesRegex(ValueError, "nwb-path-template"):
                consolidate(fits, out, unit_metadata=True, workers=1)


if __name__ == "__main__":
    unittest.main()
