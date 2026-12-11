"""Shared pieces of the multi-session launchers.

``scripts/submit_slurm.py`` (one SLURM job per session) and
``scripts/run_local.py`` (several sessions at a time on one machine) select
sessions the same way (:func:`add_session_arguments`,
:func:`sessions_from_args`), forward the same fitting options to
``gain-glm-fit`` (:func:`add_fit_arguments`, :func:`fit_arguments`), and record
the run the same way (:func:`save_run_params`).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import replace as dataclass_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from .batch import (
    add_gate_arguments,
    add_null_arguments,
    add_qc_arguments,
    gate_config_from_args,
    parse_positive_float,
)
from .dynamic_routing import MODELS, QC_COLUMN
from .model import FitConfig
from .provenance import environment
from .responsiveness import DEFAULT_GATES
from .sessions import SESSION_TYPES, select_sessions


def add_session_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--session-type",
        action="append",
        choices=SESSION_TYPES,
        help="Session set to fit; repeatable (default: brainwide)",
    )
    parser.add_argument(
        "--all-sessions",
        action="store_true",
        help="Include sessions that fail their set's behavior criterion",
    )
    parser.add_argument(
        "--datacube-version",
        help="Datacube version whose NWB files are fitted (default: dr-datacube's)",
    )
    parser.add_argument(
        "--session-id",
        action="append",
        help="Fit only these sessions; repeatable",
    )
    parser.add_argument("--limit", type=int, help="Fit only the first N sessions")


def sessions_from_args(args: argparse.Namespace) -> pl.DataFrame:
    table = select_sessions(
        args.session_type or ["brainwide"],
        behavior_pass_only=not args.all_sessions,
        datacube_version=args.datacube_version,
    )
    if args.session_id:
        unknown = sorted(set(args.session_id) - set(table["session_id"]))
        if unknown:
            raise SystemExit(
                f"not among the selected sessions (check --session-type, "
                f"--all-sessions and the NWB cache): {', '.join(unknown)}"
            )
        table = table.filter(pl.col("session_id").is_in(args.session_id))
    if args.limit:
        table = table.head(args.limit)
    return table


def add_fit_arguments(parser: argparse.ArgumentParser) -> None:
    """Options forwarded to every ``gain-glm-fit`` call."""
    parser.add_argument("--model", choices=MODELS, default="default")
    parser.add_argument(
        "--cv-split", choices=("auto", "groups", "trials"), default="auto"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int)
    parser.add_argument(
        "--dt",
        type=parse_positive_float,
        help="Override the selected model's time-bin width in seconds",
    )
    parser.add_argument("--max-iter", type=int, default=FitConfig().max_iter)
    parser.add_argument(
        "--use-instruction-trials",
        action="store_true",
        help="Include instruction trials (default: exclude them)",
    )
    parser.add_argument("--unit-limit", type=int, help="Fit only the first N units")
    add_qc_arguments(parser)
    add_null_arguments(parser)
    add_gate_arguments(parser)
    parser.add_argument("--overwrite", action="store_true")


def fit_options_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments for :func:`fit_arguments` (per-session values excluded)."""
    return {
        "model": args.model,
        "max_iter": args.max_iter,
        "folds": args.folds,
        "cv_split": args.cv_split,
        "fold_seed": args.fold_seed,
        "dt": args.dt,
        "unit_limit": args.unit_limit,
        "qc_column": args.qc_column,
        "qc_filter": args.qc_filter,
        "use_instruction_trials": args.use_instruction_trials,
        "overwrite": args.overwrite,
        "null": args.null,
        "n_null": args.n_null,
        "min_block_duration": args.min_block_duration,
        "null_seed": args.null_seed,
        "response_gates": not args.no_response_gates,
        "gate_min_spikes": args.gate_min_spikes,
        "gate_alpha": args.gate_alpha,
    }


def fit_arguments(
    nwb_path: str,
    session_id: str,
    output_dir: str | Path,
    *,
    model: str,
    max_iter: int,
    folds: int = 5,
    cv_split: str = "auto",
    fold_seed: int | None = None,
    dt: float | None = None,
    unit_limit: int | None = None,
    qc_column: str = QC_COLUMN,
    qc_filter: str | None = None,
    use_instruction_trials: bool = False,
    overwrite: bool = False,
    null: str = "shift",
    n_null: int = 1000,
    min_block_duration: float = 300.0,
    null_seed: int | None = None,
    response_gates: bool = True,
    gate_min_spikes: int = DEFAULT_GATES.min_spikes,
    gate_alpha: float = DEFAULT_GATES.alpha,
    datacube_version: str | None = None,
    n_jobs: int | None = None,
) -> list[str]:
    """``gain-glm-fit`` arguments for one session (without the program)."""
    arguments = [
        "--nwb-path", str(nwb_path),
        "--session-id", session_id,
        "--output-dir", str(output_dir),
        "--model", model,
        "--max-iter", str(max_iter),
        "--cv-split", cv_split,
    ]  # fmt: skip
    if cv_split == "trials":
        arguments += ["--folds", str(folds)]
        if fold_seed is not None:
            arguments += ["--fold-seed", str(fold_seed)]
    if dt is not None:
        arguments += ["--dt", str(dt)]
    if unit_limit is not None:
        arguments += ["--limit", str(unit_limit)]
    if qc_filter is not None:
        arguments += ["--qc-filter", qc_filter]
    else:
        arguments += ["--qc-column", qc_column]
    if use_instruction_trials:
        arguments.append("--use-instruction-trials")
    if null != "shift":
        arguments += [
            "--null", null,
            "--n-null", str(n_null),
            "--min-block-duration", str(min_block_duration),
        ]  # fmt: skip
        if null_seed is not None:
            arguments += ["--null-seed", str(null_seed)]
    if not response_gates:
        arguments.append("--no-response-gates")
    else:
        if gate_min_spikes != DEFAULT_GATES.min_spikes:
            arguments += ["--gate-min-spikes", str(gate_min_spikes)]
        if gate_alpha != DEFAULT_GATES.alpha:
            arguments += ["--gate-alpha", str(gate_alpha)]
    if datacube_version is not None:
        arguments += ["--datacube-version", datacube_version]
    if n_jobs is not None:
        arguments += ["--n-jobs", str(n_jobs)]
    if overwrite:
        arguments.append("--overwrite")
    return arguments


def pending_sessions(
    session_ids: Sequence[str], output_dir: Path, *, overwrite: bool = False
) -> list[str]:
    """Sessions whose output file does not exist yet (all of them with ``overwrite``)."""
    if overwrite:
        return list(session_ids)
    return [s for s in session_ids if not (Path(output_dir) / f"{s}.json").exists()]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def save_run_params(
    output_dir: Path,
    args: argparse.Namespace,
    sessions: Sequence[str] | pl.DataFrame,
    *,
    launcher: str | None = None,
) -> Path:
    """Write ``run_params.json`` (latest launch) and a timestamped copy.

    Records the launcher arguments, the sessions (with set, behavior-pass flag
    and NWB path when ``sessions`` is the table from :func:`sessions_from_args`),
    the model and dropouts, the gate settings and the code and package versions.
    """
    now = datetime.now(UTC)
    model = MODELS[args.model]
    if getattr(args, "dt", None) is not None:
        model = dataclass_replace(model, dt=args.dt)
    if isinstance(sessions, pl.DataFrame):
        session_rows = sessions.to_dicts()
        session_ids = sessions["session_id"].to_list()
    else:
        session_rows = None
        session_ids = list(sessions)
    gates = None
    if hasattr(args, "no_response_gates"):
        config = gate_config_from_args(args)
        gates = None if config is None else config.to_dict()
    params = {
        "launcher": launcher,
        "created_at_utc": now.isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "arguments": _jsonable(vars(args)),
        "session_ids": session_ids,
        "sessions": session_rows,
        "model": asdict(model),
        "dropouts": [asdict(dropout) for dropout in model.dropouts],
        "response_gates": gates,
        "environment": environment(),
    }
    text = json.dumps(params, indent=2, default=str) + "\n"
    output_dir = Path(output_dir)
    (output_dir / f"run_params_{now.strftime('%Y%m%dT%H%M%SZ')}.json").write_text(text)
    path = output_dir / "run_params.json"
    path.write_text(text)
    return path


STATUS_FILE = "run_status.jsonl"


def last_status(output_dir: Path) -> dict[str, dict[str, Any]]:
    """Latest ``run_status.jsonl`` record of each session (empty if none)."""
    path = Path(output_dir) / STATUS_FILE
    if not path.exists():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["session_id"]] = record
    return latest


def run_sessions(
    commands: dict[str, Sequence[str]],
    output_dir: Path,
    *,
    parallel: int = 1,
    env: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Run one command per session, at most ``parallel`` at a time.

    Each command's output goes to ``logs/<session>.log``. When a command ends,
    a record is appended to ``run_status.jsonl``: ``status`` is ``fit`` if it
    exited with 0 and ``<session>.json`` exists, else ``failed`` (with the
    last line of the log as ``error``). Returns the records.
    """
    import os
    import subprocess
    import tempfile
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    output_dir = Path(output_dir)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    cache_dir = Path(tempfile.gettempdir()) / "gain_glm_lazynwb"

    def run(session_id: str) -> dict[str, Any]:
        log = logs / f"{session_id}.log"
        session_env = dict(os.environ if env is None else env)
        # one lazynwb catalog cache per session, as one per SLURM job
        session_env.setdefault(
            "LAZYNWB_CATALOG_CACHE_PATH",
            str(cache_dir / f"catalog-{session_id}.sqlite"),
        )
        started = datetime.now(UTC)
        clock = time.perf_counter()
        with log.open("w") as stream:
            returncode = subprocess.run(
                list(commands[session_id]),
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=session_env,
                check=False,
            ).returncode
        done = returncode == 0 and (output_dir / f"{session_id}.json").exists()
        record = {
            "session_id": session_id,
            "status": "fit" if done else "failed",
            "returncode": returncode,
            "started_at_utc": started.isoformat(timespec="seconds"),
            "runtime_seconds": round(time.perf_counter() - clock, 1),
            "log": str(log.relative_to(output_dir)),
        }
        if not done:
            lines = [
                ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()
            ]
            record["error"] = lines[-1][:500] if lines else f"exit code {returncode}"
        with lock, (output_dir / STATUS_FILE).open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"{record['status']:6s} {session_id} ({record['runtime_seconds']:.0f} s)")
        return record

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        return list(pool.map(run, commands))
