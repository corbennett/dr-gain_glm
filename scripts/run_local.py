"""Fit Dynamic Routing sessions on this machine, several at a time, without SLURM.

Sessions are selected as in ``submit_slurm.py`` and each is fitted by a
separate ``gain-glm-fit`` process with the same options. ``--parallel-sessions``
sessions run at once, each with ``--n-jobs`` workers. Each session's output is
logged to ``<output-dir>/logs/<session>.log``, and one line per finished session
is appended to ``<output-dir>/run_status.jsonl``.

The run can be resumed: sessions that already have an output file are skipped,
and sessions that failed are retried unless ``--skip-failed`` is given (for
example, sessions whose NWB file lacks a table the model needs).

Example (9 sessions x 8 workers on 64 CPUs, as for the v0.0.305 runs)::

    python scripts/run_local.py --output-dir results/brainwide \\
        --null random-blocks --n-null 1000 --min-block-duration 300 \\
        --parallel-sessions 9 --n-jobs 8
"""

import argparse
import os
import sys
from pathlib import Path

from gain_glm.launch import (
    add_fit_arguments,
    add_session_arguments,
    fit_arguments,
    fit_options_from_args,
    last_status,
    pending_sessions,
    run_sessions,
    save_run_params,
    sessions_from_args,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--parallel-sessions", type=int, default=1, help="Sessions fitted at once"
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        help="Workers per session (default: available CPUs / --parallel-sessions)",
    )
    parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="Do not retry sessions whose last attempt failed",
    )
    parser.add_argument("--dry-run", action="store_true")
    add_session_arguments(parser)
    add_fit_arguments(parser)
    args = parser.parse_args(argv)

    n_jobs = args.n_jobs or max(
        1, len(os.sched_getaffinity(0)) // args.parallel_sessions
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    table = sessions_from_args(args)
    todo = pending_sessions(
        table["session_id"].to_list(), output_dir, overwrite=args.overwrite
    )
    print(
        f"{table.height} sessions selected; {table.height - len(todo)} already fitted"
    )
    if args.skip_failed:
        failed = {
            s for s, r in last_status(output_dir).items() if r["status"] == "failed"
        }
        skipped = [s for s in todo if s in failed]
        todo = [s for s in todo if s not in failed]
        if skipped:
            print(
                f"skipping {len(skipped)} previously failed sessions: {', '.join(skipped)}"
            )
    options = fit_options_from_args(args)
    rows = {r["session_id"]: r for r in table.iter_rows(named=True)}
    commands = {
        s: [
            sys.executable, "-m", "gain_glm.batch",
            *fit_arguments(
                rows[s]["nwb_path"], s, output_dir,
                datacube_version=rows[s]["datacube_version"], n_jobs=n_jobs, **options,
            ),
        ]
        for s in todo
    }  # fmt: skip
    if args.dry_run:
        for command in commands.values():
            print(" ".join(command))
        return
    save_run_params(output_dir, args, table, launcher="run_local")
    records = run_sessions(commands, output_dir, parallel=args.parallel_sessions)
    failed = [r["session_id"] for r in records if r["status"] == "failed"]
    print(f"fitted {len(records) - len(failed)} sessions; {len(failed)} failed")
    for record in records:
        if record["status"] == "failed":
            print(f"  {record['session_id']}: {record.get('error')}")


if __name__ == "__main__":
    main()
