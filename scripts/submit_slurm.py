"""Submit one ``gain-glm-fit`` SLURM job per Dynamic Routing session.

Sessions come from :func:`gain_glm.sessions.select_sessions` (behavior-pass
brainwide sessions by default; see ``--session-type``, ``--all-sessions``,
``--datacube-version`` and ``--session-id``). Cluster paths and resources are
collected in the configuration block below. Use ``--dry-run`` to inspect the
commands before submission. Sessions that already have an output file are
skipped unless ``--overwrite`` is given.
"""

import argparse
import shlex
from datetime import datetime
from pathlib import Path

import polars as pl
from simple_slurm import Slurm

from gain_glm.launch import (
    add_fit_arguments,
    add_session_arguments,
    fit_arguments,
    fit_options_from_args,
    pending_sessions,
    save_run_params,
    sessions_from_args,
)

__all__ = [
    "fit_command",
    "pending_sessions",
    "resolve_output_dir",
    "save_run_params",
    "slurm_job",
]

REPO_DIR = Path(__file__).resolve().parents[1]
PYTHON = str(REPO_DIR / ".venv/bin/python")
OUTPUT_DIR = "/allen//programs/mindscope/workgroups/dynamicrouting/corbettb/gain_glm"
LOG_DIR = REPO_DIR / "logs"
PARTITION = "braintv"
CPUS = 8
MEMORY = "32G"
WALLTIME = "24:00:00"
# one lazynwb catalog cache per job, on node-local storage
CACHE_PREFIX = (
    "export LAZYNWB_CATALOG_CACHE_PATH="
    '"${SLURM_TMPDIR:-/tmp}/lazynwb/catalog-${SLURM_JOB_ID}.sqlite"; '
)


def resolve_output_dir(output_dir: str | None) -> Path:
    """Use an explicit output directory or the date-based default."""
    if output_dir is not None:
        return Path(output_dir)
    return Path(OUTPUT_DIR) / datetime.now().astimezone().strftime("%m%d%y")


def slurm_job(session_id: str) -> Slurm:
    options = {
        "job_name": f"glm_{session_id}",
        "cpus_per_task": CPUS,
        "mem": MEMORY,
        "time": WALLTIME,
        "output": str(LOG_DIR / "%x_%j.out"),
        "error": str(LOG_DIR / "%x_%j.err"),
    }
    if PARTITION:
        options["partition"] = PARTITION
    return Slurm(**options)


def fit_command(
    nwb_path: str, session_id: str, output_dir: Path, *, python: str = PYTHON, **options
) -> str:
    """Shell command run inside one SLURM job (options: see ``fit_arguments``)."""
    arguments = fit_arguments(nwb_path, session_id, output_dir, **options)
    return CACHE_PREFIX + shlex.join([python, "-m", "gain_glm.batch", *arguments])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    add_session_arguments(parser)
    add_fit_arguments(parser)
    parser.add_argument(
        "--output-dir",
        help=f"Output directory (default: {OUTPUT_DIR}/<MMDDYY>)",
    )
    args = parser.parse_args(argv)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_output_dir = resolve_output_dir(args.output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    table = sessions_from_args(args)
    session_ids = pending_sessions(
        table["session_id"].to_list(), run_output_dir, overwrite=args.overwrite
    )
    if len(session_ids) != table.height:
        print(
            f"skipping {table.height - len(session_ids)} sessions with existing output"
        )
        table = table.filter(pl.col("session_id").is_in(session_ids))
    options = fit_options_from_args(args)
    for row in table.iter_rows(named=True):
        command = fit_command(
            row["nwb_path"],
            row["session_id"],
            run_output_dir,
            datacube_version=row["datacube_version"],
            **options,
        )
        job = slurm_job(row["session_id"])
        if args.dry_run:
            print(job)
            print(command)
        else:
            print(f"submitted {row['session_id']}: {job.sbatch(command)}")
    if not args.dry_run:
        save_run_params(run_output_dir, args, table, launcher="submit_slurm")


if __name__ == "__main__":
    main()
