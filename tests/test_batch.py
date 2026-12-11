import argparse
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gain_glm import ModelData, ModelSpec, Signal, compile_design
from gain_glm.batch import (
    compare_models,
    fit_session,
    main,
    parse_dropout,
    parse_positive_float,
    parse_qc_filter,
)
from gain_glm.dynamic_routing import DEFAULT_MODEL


class BatchTests(unittest.TestCase):
    def test_qc_filter_syntax_validation(self):
        predicate = "amplitude_cutoff <= 0.1 AND presence_ratio >= 0.7"
        self.assertEqual(parse_qc_filter(predicate), predicate)
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_qc_filter("amplitude_cutoff <=")

    def test_cli_forwards_qc_selection(self):
        base = [
            "--nwb-path",
            "session.nwb",
            "--session-id",
            "session",
            "--output-dir",
            "results",
        ]
        for option, value in (
            ("--qc-column", "custom_qc"),
            ("--qc-filter", "amplitude_cutoff <= 0.1 AND presence_ratio >= 0.7"),
        ):
            with (
                self.subTest(option=option),
                mock.patch("gain_glm.batch.fit_session") as fit,
            ):
                main([*base, option, value])
            self.assertEqual(fit.call_args.kwargs[option[2:].replace("-", "_")], value)

    def test_fit_session_applies_qc_before_limit(self):
        predicate = "amplitude_cutoff <= 0.1"
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch("gain_glm.batch.qc_unit_ids", return_value=["a", "b"]) as qc,
            mock.patch("gain_glm.batch.load_session") as load,
            mock.patch("gain_glm.batch.prepare"),
            mock.patch("gain_glm.batch.session_summary", return_value={}),
            mock.patch("gain_glm.batch.load_unit_target") as target,
            mock.patch("gain_glm.batch._evaluate_unit", return_value=("a", {})),
            mock.patch(
                "gain_glm.batch.session_response_gates",
                return_value={"a": {"early": {"gate": True}}},
            ) as gates,
        ):
            path = fit_session(
                "session.nwb",
                "session",
                directory,
                qc_filter=predicate,
                limit=1,
                n_jobs=1,
            )
            payload = json.loads(path.read_text())
        qc.assert_called_once_with(
            "session.nwb", qc_column="is_qc_pass", qc_filter=predicate
        )
        target.assert_called_once_with(load.return_value, "a")
        self.assertEqual(list(payload["units"]), ["a"])
        # gates are computed for the fitted units and stored with each unit
        self.assertEqual(list(gates.call_args.args[1]), ["a"])
        self.assertEqual(
            payload["units"]["a"]["response_gates"], {"early": {"gate": True}}
        )
        self.assertEqual(payload["response_gates"]["min_spikes"], 50)

    def test_fit_session_records_provenance_and_settings(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch("gain_glm.batch.qc_unit_ids", return_value=["a", "b"]),
            mock.patch("gain_glm.batch.load_session"),
            mock.patch("gain_glm.batch.prepare"),
            mock.patch("gain_glm.batch.session_summary", return_value={"n_trials": 3}),
            mock.patch("gain_glm.batch.load_unit_target"),
            mock.patch("gain_glm.batch._evaluate_unit", return_value=("a", {})),
            mock.patch("gain_glm.batch.session_response_gates", return_value={}),
        ):
            nwb = "s3://bucket/nwb/v0.0.305/session.nwb"
            path = fit_session(
                nwb, "session", directory, n_jobs=1, limit=1, qc_filter="snr > 1"
            )
            payload = json.loads(path.read_text())
            path2 = fit_session(
                nwb, "other", directory, n_jobs=1, datacube_version="v9.9.9"
            )
            payload2 = json.loads(path2.read_text())
        prov = payload["provenance"]
        self.assertEqual(prov["nwb_path"], nwb)
        self.assertEqual(prov["datacube_version"], "v0.0.305")
        self.assertEqual(prov["datacube_version_source"], "nwb_path")
        self.assertIn("lazynwb", prov["packages"])
        self.assertIn("commit", prov["gain_glm"])
        self.assertTrue(prov["started_at_utc"].endswith("+00:00"))
        self.assertEqual(payload2["provenance"]["datacube_version"], "v9.9.9")
        self.assertEqual(payload2["provenance"]["datacube_version_source"], "argument")
        settings = payload["settings"]
        self.assertEqual(settings["qc_filter"], "snr > 1")
        self.assertIsNone(settings["qc_column"])
        self.assertEqual((settings["unit_limit"], settings["n_units"]), (1, 1))
        self.assertEqual(settings["fit"]["max_iter"], 200)
        self.assertEqual(settings["cv"]["split"], "auto")
        self.assertEqual(
            [d["name"] for d in settings["dropouts"]],
            [d.name for d in DEFAULT_MODEL.dropouts],
        )
        self.assertEqual(payload["session_summary"], {"n_trials": 3})

    def test_session_summary_counts(self):
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        from test_dynamic_routing import DynamicRoutingAdapterTests

        from gain_glm.batch import session_summary
        from gain_glm.dynamic_routing import prepare

        helper = DynamicRoutingAdapterTests("test_named_inputs_are_task_relative")
        session = helper.make_session()
        summary = session_summary(session, prepare(session, DEFAULT_MODEL))
        self.assertEqual(summary["n_trials"], 2)
        self.assertEqual(summary["n_included_trials"], 2)
        self.assertEqual(summary["n_context_blocks"], 2)
        self.assertAlmostEqual(summary["task_duration_s"], 2.0)
        self.assertEqual(summary["n_time_bins"], 80)
        self.assertEqual(summary["n_fit_rows"], 80)

    def test_cli_forwards_datacube_version(self):
        base = ["--nwb-path", "s.nwb", "--session-id", "s", "--output-dir", "out"]
        with mock.patch("gain_glm.batch.fit_session") as fit:
            main(base + ["--datacube-version", "v0.0.305"])
        self.assertEqual(fit.call_args.kwargs["datacube_version"], "v0.0.305")

    def test_fit_session_can_skip_response_gates(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch("gain_glm.batch.qc_unit_ids", return_value=["a"]),
            mock.patch("gain_glm.batch.load_session"),
            mock.patch("gain_glm.batch.prepare"),
            mock.patch("gain_glm.batch.session_summary", return_value={}),
            mock.patch("gain_glm.batch.load_unit_target"),
            mock.patch("gain_glm.batch._evaluate_unit", return_value=("a", {})),
            mock.patch("gain_glm.batch.session_response_gates") as gates,
        ):
            path = fit_session(
                "session.nwb", "session", directory, n_jobs=1, response_gates=None
            )
            payload = json.loads(path.read_text())
        gates.assert_not_called()
        self.assertIsNone(payload["response_gates"])
        self.assertNotIn("response_gates", payload["units"]["a"])

    def test_cli_forwards_gate_options(self):
        from gain_glm.responsiveness import GateConfig

        base = ["--nwb-path", "s.nwb", "--session-id", "s", "--output-dir", "out"]
        with mock.patch("gain_glm.batch.fit_session") as fit:
            main(base)
        self.assertEqual(fit.call_args.kwargs["response_gates"], GateConfig())
        with mock.patch("gain_glm.batch.fit_session") as fit:
            main(base + ["--gate-min-spikes", "100", "--gate-alpha", "0.01"])
        self.assertEqual(
            fit.call_args.kwargs["response_gates"],
            GateConfig(min_spikes=100, alpha=0.01),
        )
        with mock.patch("gain_glm.batch.fit_session") as fit:
            main(base + ["--no-response-gates"])
        self.assertIsNone(fit.call_args.kwargs["response_gates"])

    def test_comparison_qc_and_explicit_unit_override(self):
        model = ModelSpec((Signal("x", window=(0, 0), n_basis=1),), name="test", dt=0.1)
        predicate = "presence_ratio >= 0.7"
        for unit_ids in (None, ["explicit"]):
            with (
                self.subTest(unit_ids=unit_ids),
                mock.patch("gain_glm.batch.qc_unit_ids", return_value=["a", "b"]) as qc,
                mock.patch("gain_glm.batch.load_session"),
                mock.patch("gain_glm.batch.prepare") as prepare,
                mock.patch("gain_glm.batch.load_unit_target") as target,
            ):
                result = prepare.return_value.evaluate.return_value
                result.cv.r2_per_fold = np.array([0.1])
                result.cv.converged_per_fold = np.array([True])
                result.dropouts = {}
                with mock.patch("gain_glm.batch.pl.DataFrame"):
                    compare_models(
                        "session.nwb",
                        [model],
                        unit_ids=unit_ids,
                        unit_limit=1,
                        qc_filter=predicate,
                    )
                self.assertEqual(
                    target.call_args.args[1], "a" if unit_ids is None else "explicit"
                )
                self.assertEqual(target.call_count, 1)
                if unit_ids is None:
                    qc.assert_called_once_with(
                        "session.nwb", qc_column="is_qc_pass", qc_filter=predicate
                    )
                else:
                    qc.assert_not_called()

    def test_cli_dropout_syntax(self):
        self.assertEqual(parse_dropout("gain:context").remove_gains, ("context",))
        self.assertEqual(parse_dropout("group:face").groups, ("face",))
        self.assertEqual(
            parse_dropout("predictors:licks,rewards").remove_predictors,
            ("licks", "rewards"),
        )
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_dropout("context")

    def test_positive_float_parser_rejects_invalid_dt(self):
        self.assertEqual(parse_positive_float("0.05"), 0.05)
        for value in ("0", "-0.1", "nan", "inf"):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                parse_positive_float(value)

    def test_cli_forwards_cv_options_and_overrides_model_dt(self):
        with mock.patch("gain_glm.batch.fit_session") as fit_session:
            main(
                [
                    "--nwb-path",
                    "session.nwb",
                    "--session-id",
                    "session",
                    "--output-dir",
                    "results",
                    "--folds",
                    "7",
                    "--cv-split",
                    "trials",
                    "--fold-seed",
                    "13",
                    "--dt",
                    "0.05",
                    "--use-instruction-trials",
                ]
            )

        options = fit_session.call_args.kwargs
        self.assertEqual(options["cv"].folds, 7)
        self.assertEqual(options["cv"].seed, 13)
        self.assertEqual(options["cv"].split, "trials")
        self.assertEqual(options["model"].dt, 0.05)
        self.assertTrue(options["use_instruction_trials"])

    def test_cli_forwards_null_options(self):
        base = [
            "--nwb-path",
            "session.nwb",
            "--session-id",
            "session",
            "--output-dir",
            "results",
        ]
        with mock.patch("gain_glm.batch.fit_session") as fit_session:
            main(base)
        self.assertEqual(fit_session.call_args.kwargs["null"], "shift")
        with mock.patch("gain_glm.batch.fit_session") as fit_session:
            main(
                [
                    *base,
                    "--null",
                    "random-blocks",
                    "--n-null",
                    "500",
                    "--min-block-duration",
                    "240",
                    "--null-seed",
                    "9",
                ]
            )
        options = fit_session.call_args.kwargs
        self.assertEqual(options["null"], "random-blocks")
        self.assertEqual(options["n_null"], 500)
        self.assertEqual(options["min_block_duration"], 240.0)
        self.assertEqual(options["null_seed"], 9)

    def test_fit_session_random_block_null_is_shared_and_recorded(self):
        import zlib

        from gain_glm import NullConfig

        null = NullConfig(method="labels", labels=np.ones((2, 3)))
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch("gain_glm.batch.qc_unit_ids", return_value=["a", "b"]),
            mock.patch("gain_glm.batch.load_session") as load,
            mock.patch("gain_glm.batch.prepare"),
            mock.patch("gain_glm.batch.session_summary", return_value={}),
            mock.patch("gain_glm.batch.load_unit_target"),
            mock.patch("gain_glm.batch.random_block_null", return_value=null) as make,
            mock.patch(
                "gain_glm.batch._evaluate_unit", side_effect=lambda unit, *a: (unit, {})
            ) as evaluate_unit,
            mock.patch("gain_glm.batch.session_response_gates", return_value={}),
        ):
            path = fit_session(
                "session.nwb",
                "session",
                directory,
                n_jobs=1,
                null="random-blocks",
                n_null=50,
                min_block_duration=200.0,
            )
            payload = json.loads(path.read_text())
        seed = zlib.crc32(b"session")
        make.assert_called_once_with(
            load.return_value, 50, min_block_duration=200.0, seed=seed
        )
        self.assertEqual(
            [call.args[-1] for call in evaluate_unit.call_args_list], [null, null]
        )
        self.assertEqual(
            payload["null"],
            {
                "method": "random-blocks",
                "n_null": 50,
                "min_block_duration": 200.0,
                "seed": seed,
            },
        )

    def test_fit_session_rejects_unknown_null(self):
        with self.assertRaisesRegex(ValueError, "null must be one of"):
            fit_session("session.nwb", "session", "results", null="labels")

    def test_prepared_design_is_process_serializable(self):
        trial_index = np.repeat(np.arange(3), 4)
        data = ModelData(
            dt=0.1,
            trial_index=trial_index,
            signals={"x": np.arange(trial_index.size)},
        )
        prepared = compile_design(
            ModelSpec(
                (Signal("x", window=(0, 0), n_basis=1),),
                name="synthetic",
                dt=0.1,
            ),
            data,
        )
        restored = pickle.loads(pickle.dumps(prepared))
        self.assertEqual(restored.spec.name, "synthetic")
        self.assertEqual(restored.base_blocks["x"].shape, (12, 1))

    def test_fit_session_logs_elapsed_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            with (
                mock.patch("gain_glm.batch.qc_unit_ids", return_value=[]),
                mock.patch("gain_glm.batch.load_session"),
                mock.patch("gain_glm.batch.prepare"),
                mock.patch("gain_glm.batch.session_summary", return_value={}),
                mock.patch(
                    "gain_glm.batch.time.perf_counter",
                    side_effect=(10.0, 12.5),
                ),
            ):
                fit_session("session.nwb", "session", output_dir, n_jobs=1)

            result = json.loads((output_dir / "session.json").read_text())
            has_separate_runtime_file = (output_dir / "session_runtime.json").exists()

        self.assertEqual(result["session_id"], "session")
        self.assertEqual(result["runtime_seconds"], 2.5)
        self.assertFalse(has_separate_runtime_file)

    def test_model_comparison_requires_a_shared_time_grid_and_fit_rows(self):
        predictor = (Signal("x", window=(0, 0), n_basis=1),)
        first = ModelSpec(predictor, name="first", dt=0.1)
        different_dt = ModelSpec(predictor, name="different_dt", dt=0.2)
        different_rows = ModelSpec(
            predictor,
            name="different_rows",
            dt=0.1,
            fit_window=(-0.1, 0.2),
            fit_events=("cue",),
        )

        with self.assertRaisesRegex(ValueError, "same dt"):
            compare_models("unused.nwb", (first, different_dt))
        with self.assertRaisesRegex(ValueError, "same fit window and events"):
            compare_models("unused.nwb", (first, different_rows))


if __name__ == "__main__":
    unittest.main()
