import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

from gain_glm.launch import last_status, run_sessions
from scripts.run_local import main

SESSIONS = pl.DataFrame(
    {
        "session_id": ["s_1", "s_2", "s_3"],
        "session_type": ["brainwide"] * 3,
        "is_behavior_pass": [True] * 3,
        "nwb_path": [f"s3://cache/nwb/v0.0.305/s_{i}.nwb" for i in (1, 2, 3)],
        "datacube_version": ["v0.0.305"] * 3,
    }
)


class RunSessionsTests(unittest.TestCase):
    def test_status_logs_and_resume_record(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write = "import sys; print('fitting'); open(sys.argv[1], 'w').write('{}')"
            commands = {
                "ok": [sys.executable, "-c", write, str(out / "ok.json")],
                "bad": [
                    sys.executable,
                    "-c",
                    "print('no eye tracking'); raise SystemExit(3)",
                ],
                "silent": [
                    sys.executable,
                    "-c",
                    "pass",
                ],  # exits 0 but writes no output
            }
            with mock.patch("builtins.print"):
                records = run_sessions(commands, out, parallel=2)
            status = {r["session_id"]: r for r in records}
            self.assertEqual(status["ok"]["status"], "fit")
            self.assertEqual(status["bad"]["status"], "failed")
            self.assertEqual(status["bad"]["returncode"], 3)
            self.assertEqual(status["bad"]["error"], "no eye tracking")
            self.assertEqual(status["silent"]["status"], "failed")
            self.assertEqual((out / "logs" / "ok.log").read_text(), "fitting\n")
            lines = (out / "run_status.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(
                {k: v["status"] for k, v in last_status(out).items()},
                {"ok": "fit", "bad": "failed", "silent": "failed"},
            )

    def test_last_status_keeps_latest_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run_status.jsonl"
            path.write_text(
                json.dumps({"session_id": "a", "status": "failed"})
                + "\n"
                + json.dumps({"session_id": "a", "status": "fit"})
                + "\n"
            )
            self.assertEqual(last_status(Path(directory))["a"]["status"], "fit")
            self.assertEqual(last_status(Path(directory) / "missing"), {})


class RunLocalCliTests(unittest.TestCase):
    def run_main(self, argv, directory):
        with (
            mock.patch("gain_glm.launch.select_sessions", return_value=SESSIONS),
            mock.patch("scripts.run_local.run_sessions", return_value=[]) as run,
            mock.patch("builtins.print") as printed,
        ):
            main(["--output-dir", directory, *argv])
        return run, printed

    def test_commands_skip_done_and_failed_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "s_1.json").touch()
            (out / "run_status.jsonl").write_text(
                json.dumps({"session_id": "s_2", "status": "failed"}) + "\n"
            )
            run, _ = self.run_main(
                [
                    "--parallel-sessions",
                    "2",
                    "--n-jobs",
                    "4",
                    "--null",
                    "random-blocks",
                    "--skip-failed",
                ],
                directory,
            )
            params = json.loads((out / "run_params.json").read_text())
        (commands,) = run.call_args.args[:1]
        self.assertEqual(list(commands), ["s_3"])
        command = commands["s_3"]
        self.assertEqual(command[:3], [sys.executable, "-m", "gain_glm.batch"])
        self.assertEqual(command[command.index("--n-jobs") + 1], "4")
        self.assertEqual(command[command.index("--datacube-version") + 1], "v0.0.305")
        self.assertEqual(command[command.index("--null") + 1], "random-blocks")
        self.assertEqual(run.call_args.kwargs["parallel"], 2)
        self.assertEqual(params["launcher"], "run_local")
        self.assertEqual(len(params["sessions"]), 3)

    def test_failed_sessions_are_retried_by_default_and_dry_run_runs_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "run_status.jsonl").write_text(
                json.dumps({"session_id": "s_2", "status": "failed"}) + "\n"
            )
            run, printed = self.run_main(["--dry-run"], directory)
            self.assertFalse((out / "run_params.json").exists())
        run.assert_not_called()
        commands = [
            c.args[0]
            for c in printed.call_args_list
            if "gain_glm.batch" in str(c.args[0])
        ]
        self.assertEqual(len(commands), 3)


if __name__ == "__main__":
    unittest.main()
