import argparse
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

from scripts.submit_slurm import (
    CACHE_PREFIX,
    fit_command,
    main,
    pending_sessions,
    resolve_output_dir,
    save_run_params,
)

SESSIONS = pl.DataFrame(
    {
        "session_id": ["s_1", "s_2", "s_3"],
        "session_type": ["naive"] * 3,
        "is_behavior_pass": [True, False, True],
        "nwb_path": [f"s3://cache/nwb/v0.0.305/s_{i}.nwb" for i in (1, 2, 3)],
        "datacube_version": ["v0.0.305"] * 3,
    }
)


class SubmitSlurmTests(unittest.TestCase):
    def test_fit_command_quotes_and_forwards_qc_filter(self):
        predicate = "amplitude_cutoff <= 0.1 AND decoder_label = 'good'"
        command = fit_command(
            "session.nwb",
            "session",
            Path("results"),
            model="default",
            max_iter=50,
            qc_filter=predicate,
        )
        arguments = shlex.split(command)
        self.assertEqual(arguments[arguments.index("--qc-filter") + 1], predicate)
        self.assertNotIn("--qc-column", arguments)

    def test_fit_command_forwards_custom_qc_column(self):
        command = fit_command(
            "session.nwb",
            "session",
            Path("results"),
            model="default",
            max_iter=50,
            qc_column="custom_qc",
        )
        self.assertIn("--qc-column custom_qc", command)

    def test_resolve_output_dir_accepts_explicit_path(self):
        self.assertEqual(
            resolve_output_dir("results/experiment-a"), Path("results/experiment-a")
        )

    def test_pending_sessions_excludes_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            (output_dir / "done.json").touch()

            self.assertEqual(
                pending_sessions(["done", "new"], output_dir),
                ["new"],
            )
            self.assertEqual(
                pending_sessions(["done", "new"], output_dir, overwrite=True),
                ["done", "new"],
            )

    def test_fit_command_forwards_cv_and_dt_options(self):
        command = fit_command(
            "session.nwb",
            "session",
            Path("results"),
            model="default",
            max_iter=50,
            folds=7,
            cv_split="trials",
            fold_seed=0,
            dt=0.05,
            use_instruction_trials=True,
        )

        self.assertIn("--folds 7", command)
        self.assertIn("--cv-split trials", command)
        self.assertIn("--fold-seed 0", command)
        self.assertIn("--dt 0.05", command)
        self.assertIn("--use-instruction-trials", command)

    def test_fit_command_omits_optional_cv_seed_and_dt(self):
        command = fit_command(
            "session.nwb",
            "session",
            Path("results"),
            model="default",
            max_iter=50,
            folds=5,
        )

        self.assertNotIn("--folds", command)
        self.assertIn("--cv-split auto", command)
        self.assertNotIn("--fold-seed", command)
        self.assertNotIn("--dt", command)
        self.assertNotIn("--use-instruction-trials", command)

    def test_fit_command_forwards_random_block_null(self):
        command = fit_command(
            "session.nwb",
            "session",
            Path("results"),
            model="default",
            max_iter=50,
            null="random-blocks",
            n_null=500,
            min_block_duration=240.0,
            null_seed=3,
        )
        arguments = shlex.split(command)
        self.assertEqual(arguments[arguments.index("--null") + 1], "random-blocks")
        self.assertEqual(arguments[arguments.index("--n-null") + 1], "500")
        self.assertEqual(
            arguments[arguments.index("--min-block-duration") + 1], "240.0"
        )
        self.assertEqual(arguments[arguments.index("--null-seed") + 1], "3")

    def test_fit_command_omits_null_options_for_shift_null(self):
        command = fit_command(
            "session.nwb", "session", Path("results"), model="default", max_iter=50
        )
        for option in ("--null", "--n-null", "--min-block-duration", "--null-seed"):
            self.assertNotIn(option, command)

    def test_run_params_record_overridden_dt_and_cv_options(self):
        args = argparse.Namespace(
            model="default",
            dt=0.05,
            folds=7,
            fold_seed=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            save_run_params(output_dir, args, ["session"])
            params = json.loads((output_dir / "run_params.json").read_text())

        self.assertEqual(params["model"]["dt"], 0.05)
        self.assertEqual(params["arguments"]["folds"], 7)
        self.assertEqual(params["arguments"]["fold_seed"], 0)

    def test_fit_command_round_trips_through_the_shell(self):
        command = fit_command(
            "s3://b/nwb/v0.0.305/s.nwb",
            "s",
            Path("out dir"),
            model="default",
            max_iter=50,
            python="/py",
            null="random-blocks",
            datacube_version="v0.0.305",
            n_jobs=8,
        )
        self.assertTrue(command.startswith(CACHE_PREFIX))
        arguments = shlex.split(command[len(CACHE_PREFIX) :])
        self.assertEqual(arguments[:3], ["/py", "-m", "gain_glm.batch"])
        self.assertEqual(arguments[arguments.index("--output-dir") + 1], "out dir")
        self.assertEqual(
            arguments[arguments.index("--datacube-version") + 1], "v0.0.305"
        )
        self.assertEqual(arguments[arguments.index("--n-jobs") + 1], "8")

    def test_fit_command_forwards_gate_options(self):
        def command(**options):
            return fit_command(
                "s.nwb", "s", Path("r"), model="default", max_iter=50, **options
            )

        self.assertNotIn("gate", command())
        self.assertIn("--no-response-gates", command(response_gates=False))
        custom = command(gate_min_spikes=100, gate_alpha=0.01)
        self.assertIn("--gate-min-spikes 100", custom)
        self.assertIn("--gate-alpha 0.01", custom)

    def run_main(self, argv, directory):
        with (
            mock.patch(
                "gain_glm.launch.select_sessions", return_value=SESSIONS
            ) as select,
            mock.patch("scripts.submit_slurm.LOG_DIR", Path(directory) / "logs"),
            mock.patch("scripts.submit_slurm.Slurm.sbatch", return_value=7) as sbatch,
            mock.patch("builtins.print") as printed,
        ):
            main(["--output-dir", directory, *argv])
        return select, sbatch, printed

    def test_dry_run_selects_sessions_and_skips_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "s_1.json").touch()
            select, sbatch, printed = self.run_main(
                [
                    "--dry-run",
                    "--session-type",
                    "naive",
                    "--all-sessions",
                    "--datacube-version",
                    "v0.0.305",
                    "--null",
                    "random-blocks",
                ],
                directory,
            )
            self.assertFalse((Path(directory) / "run_params.json").exists())
        select.assert_called_once_with(
            ["naive"], behavior_pass_only=False, datacube_version="v0.0.305"
        )
        sbatch.assert_not_called()
        commands = [
            c.args[0]
            for c in printed.call_args_list
            if "gain_glm.batch" in str(c.args[0])
        ]
        self.assertEqual(len(commands), 2)
        self.assertIn("--session-id s_2", commands[0])
        self.assertIn("--datacube-version v0.0.305", commands[0])
        self.assertIn("--null random-blocks", commands[0])

    def test_submission_records_sessions_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            _, sbatch, _ = self.run_main(["--session-id", "s_3"], directory)
            params = json.loads((Path(directory) / "run_params.json").read_text())
            stamped = list(Path(directory).glob("run_params_*.json"))
        self.assertEqual(sbatch.call_count, 1)
        self.assertEqual(params["launcher"], "submit_slurm")
        self.assertEqual(params["session_ids"], ["s_3"])
        self.assertEqual(
            params["sessions"][0]["nwb_path"], "s3://cache/nwb/v0.0.305/s_3.nwb"
        )
        self.assertEqual(params["response_gates"]["min_spikes"], 50)
        self.assertIn("lazynwb", params["environment"]["packages"])
        self.assertEqual(len(stamped), 1)

    def test_unknown_session_id_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(SystemExit):
            self.run_main(["--dry-run", "--session-id", "nope"], directory)


if __name__ == "__main__":
    unittest.main()
