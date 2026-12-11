"""Batch fitting, model comparison, and CLI orchestration."""

from __future__ import annotations

import argparse
import json
import time
import zlib
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import replace as dataclass_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from .design import PreparedDesign
from .dynamic_routing import (
    DEFAULT_MODEL,
    MODELS,
    QC_COLUMN,
    load_session,
    load_unit_target,
    prepare,
    qc_unit_ids,
    random_block_null,
)
from .evaluation import CVConfig, NullConfig
from .model import Dropout, FitConfig, ModelSpec
from .provenance import session_provenance
from .responsiveness import DEFAULT_GATES, GateConfig, session_response_gates


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _evaluate_unit(
    unit_id: str,
    y: np.ndarray,
    prepared: PreparedDesign,
    fit: FitConfig,
    cv: CVConfig,
    dropouts: Sequence[Dropout],
    null: NullConfig | None = None,
) -> tuple[str, dict]:
    with threadpool_limits(1):
        result = prepared.evaluate(y, fit=fit, cv=cv, dropouts=dropouts, null=null)
    return unit_id, result.to_dict()


def session_summary(session, prepared: PreparedDesign) -> dict[str, Any]:
    """Trial, block and row counts of a loaded session (stored with each fit)."""
    included = np.asarray(session.included_trial_mask, dtype=bool)
    fit_mask = getattr(prepared, "fit_mask", None)
    return {
        "n_trials": int(session.data.n_trials),
        "n_included_trials": int(included.sum()),
        "n_context_blocks": int(np.unique(session.data.cv_groups).size),
        "task_duration_s": float(session.task_end_time - session.task_start_time),
        "n_time_bins": int(session.n_time),
        "n_fit_rows": None if fit_mask is None else int(np.sum(fit_mask)),
    }


def fit_session(
    nwb_path: str,
    session_id: str,
    output_dir: str | Path,
    *,
    model: ModelSpec = DEFAULT_MODEL,
    dropouts: Sequence[Dropout] | None = None,
    fit: FitConfig | None = None,
    cv: CVConfig | None = None,
    n_jobs: int = -1,
    limit: int | None = None,
    qc_column: str = QC_COLUMN,
    qc_filter: pl.Expr | str | None = None,
    use_instruction_trials: bool = False,
    overwrite: bool = False,
    null: str = "shift",
    n_null: int = 1000,
    min_block_duration: float = 300.0,
    null_seed: int | None = None,
    response_gates: GateConfig | None = DEFAULT_GATES,
    datacube_version: str | None = None,
) -> Path:
    """Fit selected units, using ``qc_filter`` in place of ``qc_column`` if given.

    ``response_gates`` (default :class:`GateConfig`) adds each unit's
    context-blind stimulus-responsiveness gates under
    ``units[<id>]["response_gates"]`` (see :mod:`gain_glm.responsiveness`);
    pass ``None`` to skip them.

    The output also records ``provenance`` (code and package versions, NWB
    path, datacube version, start time; see :mod:`gain_glm.provenance`),
    ``settings`` (unit selection, fit, CV and dropout configuration) and
    ``session_summary`` (trial, block and row counts). ``datacube_version``
    is recorded as given, otherwise inferred from ``nwb_path``.

    ``null="random-blocks"`` tests permutation dropouts against ``n_null``
    pseudo-contexts with random block boundaries (every block at least
    ``min_block_duration`` s), shared by all units of the session. The seed
    defaults to a hash of ``session_id`` so reruns reproduce the labels.
    """
    if null not in NULL_CHOICES:
        raise ValueError(f"null must be one of {NULL_CHOICES}")
    output_path = Path(output_dir) / f"{session_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        print(f"[{session_id}] {output_path} exists; skipping")
        return output_path

    started = time.perf_counter()
    started_at = datetime.now(UTC)
    units = qc_unit_ids(nwb_path, qc_column=qc_column, qc_filter=qc_filter)
    if limit is not None:
        units = units[:limit]
    session = load_session(
        nwb_path,
        model,
        use_instruction_trials=use_instruction_trials,
    )
    prepared = prepare(session, model)
    null_info: dict[str, Any] = {"method": "shift"}
    null_config = None
    if null == "random-blocks":
        seed = zlib.crc32(session_id.encode()) if null_seed is None else null_seed
        null_config = random_block_null(
            session, n_null, min_block_duration=min_block_duration, seed=seed
        )
        null_info = {
            "method": "random-blocks",
            "n_null": n_null,
            "min_block_duration": min_block_duration,
            "seed": seed,
        }
    targets = {unit: load_unit_target(session, unit) for unit in units}
    gates = (
        session_response_gates(session, targets, response_gates)
        if response_gates is not None
        else {}
    )
    fit_config = FitConfig() if fit is None else fit
    cv_config = CVConfig() if cv is None else cv
    dropout_requests = model.dropouts if dropouts is None else tuple(dropouts)
    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_evaluate_unit)(
            unit,
            targets[unit],
            prepared,
            fit_config,
            cv_config,
            dropout_requests,
            null_config,
        )
        for unit in units
    )
    payload = {
        "session_id": session_id,
        "model": model.name,
        "dt": model.dt,
        "fit_window": model.fit_window,
        "fit_events": model.fit_events,
        "use_instruction_trials": use_instruction_trials,
        "null": null_info,
        "response_gates": None if response_gates is None else response_gates.to_dict(),
        "settings": {
            "qc_column": qc_column if qc_filter is None else None,
            "qc_filter": None if qc_filter is None else str(qc_filter),
            "unit_limit": limit,
            "n_units": len(units),
            "fit": asdict(fit_config),
            "cv": asdict(cv_config),
            "dropouts": [asdict(dropout) for dropout in dropout_requests],
        },
        "session_summary": session_summary(session, prepared),
        "provenance": session_provenance(
            nwb_path, datacube_version=datacube_version, started_at=started_at
        ),
        "runtime_seconds": time.perf_counter() - started,
        "units": {
            unit: (
                result | {"response_gates": gates[unit]} if unit in gates else result
            )
            for unit, result in results
        },
    }
    with output_path.open("w") as stream:
        json.dump(payload, stream, default=_json_default, indent=2)
        stream.write("\n")
    return output_path


def compare_models(
    nwb_path: str,
    models: Sequence[ModelSpec],
    *,
    unit_ids: Sequence[str] | None = None,
    dropouts: Sequence[Dropout] | None = None,
    fit: FitConfig | None = None,
    cv: CVConfig | None = None,
    unit_limit: int = 8,
    qc_column: str = QC_COLUMN,
    qc_filter: pl.Expr | str | None = None,
    use_instruction_trials: bool = False,
) -> pl.DataFrame:
    """Compare models with shared data; explicit ``unit_ids`` bypass QC selection."""
    if not models:
        raise ValueError("at least one model is required")
    reference = models[0]
    if any(not np.isclose(model.dt, reference.dt) for model in models[1:]):
        raise ValueError("compared models must use the same dt")
    if any(
        (model.fit_window, model.fit_events)
        != (reference.fit_window, reference.fit_events)
        for model in models[1:]
    ):
        raise ValueError("compared models must use the same fit window and events")
    session = load_session(
        nwb_path,
        *models,
        use_instruction_trials=use_instruction_trials,
    )
    prepared = {model.name: prepare(session, model) for model in models}
    if len(prepared) != len(models):
        raise ValueError("model names must be unique")
    units = (
        list(unit_ids)
        if unit_ids is not None
        else qc_unit_ids(nwb_path, qc_column=qc_column, qc_filter=qc_filter)[
            :unit_limit
        ]
    )
    targets = {unit: load_unit_target(session, unit) for unit in units}
    fit_config = FitConfig() if fit is None else fit
    cv_config = CVConfig() if cv is None else cv

    rows: list[dict[str, Any]] = []
    for model in models:
        dropout_requests = model.dropouts if dropouts is None else tuple(dropouts)
        for unit in units:
            with threadpool_limits(1):
                result = prepared[model.name].evaluate(
                    targets[unit],
                    fit=fit_config,
                    cv=cv_config,
                    dropouts=dropout_requests,
                )
            row: dict[str, Any] = {
                "model": model.name,
                "unit_id": unit,
                "train_r2": result.train_r2,
                "cv_r2": result.cv.r2,
                "cv_split": result.cv.split,
                "n_cv_folds": result.cv.r2_per_fold.size,
                "worst_fold_r2": float(np.min(result.cv.r2_per_fold)),
                "n_iter": result.fit.n_iter,
                "converged": result.fit.converged,
                "cv_converged": result.cv.converged,
                "n_converged_folds": int(np.sum(result.cv.converged_per_fold)),
            }
            for name, dropout in result.dropouts.items():
                row[f"delta_r2_{name}"] = dropout.delta_r2
                if dropout.permutation is not None:
                    row[f"permutation_p_{name}"] = dropout.permutation.p_value
            rows.append(row)
    return pl.DataFrame(rows)


NULL_CHOICES = ("shift", "random-blocks")


def add_null_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose the permutation-test null options on each workflow CLI."""
    parser.add_argument(
        "--null",
        choices=NULL_CHOICES,
        default="shift",
        help=(
            "Permutation-test null: linear trial shifts (default) or pseudo-"
            "contexts with randomly placed block boundaries"
        ),
    )
    parser.add_argument(
        "--n-null",
        type=int,
        default=1000,
        help="Number of random-block pseudo-contexts (default: 1000)",
    )
    parser.add_argument(
        "--min-block-duration",
        type=parse_positive_float,
        default=300.0,
        help="Minimum random-block duration in seconds (default: 300)",
    )
    parser.add_argument(
        "--null-seed",
        type=int,
        help="Random-block seed (default: hash of the session id)",
    )


def add_gate_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose the stimulus-responsiveness gate options (see gain_glm.responsiveness)."""
    defaults = GateConfig()
    parser.add_argument(
        "--no-response-gates",
        action="store_true",
        help="Do not compute the early/late stimulus-responsiveness gates",
    )
    parser.add_argument(
        "--gate-min-spikes",
        type=int,
        default=defaults.min_spikes,
        help=f"Gate spike budget per window (default: {defaults.min_spikes})",
    )
    parser.add_argument(
        "--gate-alpha",
        type=parse_positive_float,
        default=defaults.alpha,
        help=f"Gate Bonferroni-corrected response threshold (default: {defaults.alpha})",
    )


def gate_config_from_args(args: argparse.Namespace) -> GateConfig | None:
    if args.no_response_gates:
        return None
    return GateConfig(min_spikes=args.gate_min_spikes, alpha=args.gate_alpha)


def parse_dropout(value: str) -> Dropout:
    """Parse ``gain:name``, ``group:name``, or ``predictors:a,b``."""
    try:
        kind, names = value.split(":", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "dropouts use gain:name, group:name, or predictors:a,b"
        ) from error
    if kind == "gain":
        return Dropout.gain(names)
    if kind == "group":
        return Dropout.group(names)
    if kind == "predictors":
        predictors = tuple(name for name in names.split(",") if name)
        return Dropout.predictors(*predictors)
    raise argparse.ArgumentTypeError(f"unknown dropout kind {kind!r}")


def parse_positive_float(value: str) -> float:
    """Parse a finite, positive command-line float."""
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a finite positive number")
    return parsed


def parse_qc_filter(value: str) -> str:
    """Validate SQL expression syntax while retaining text for job submission."""
    try:
        pl.sql_expr(value)
    except pl.exceptions.PolarsError as error:
        raise argparse.ArgumentTypeError(f"invalid QC filter: {error}") from error
    return value


def add_qc_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose the same alternative QC selectors on each workflow CLI."""
    qc_options = parser.add_mutually_exclusive_group()
    qc_options.add_argument(
        "--qc-column",
        default=QC_COLUMN,
        help=f"Boolean unit QC column (default: {QC_COLUMN})",
    )
    qc_options.add_argument(
        "--qc-filter",
        type=parse_qc_filter,
        help="SQL boolean expression replacing the QC column check; noise is excluded",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nwb-path", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", choices=MODELS, default="default")
    dropout_options = parser.add_mutually_exclusive_group()
    dropout_options.add_argument(
        "--dropout",
        action="append",
        type=parse_dropout,
        help="Repeatable: gain:name, group:name, or predictors:a,b",
    )
    dropout_options.add_argument(
        "--no-dropouts",
        action="store_true",
        help="Disable the model's declared dropout comparisons",
    )
    parser.add_argument(
        "--cv-split",
        choices=("auto", "groups", "trials"),
        default="auto",
        help=(
            "Outer split: auto uses data groups when present; groups leaves "
            "out each group; trials uses --folds/--fold-seed"
        ),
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
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--limit", type=int)
    add_qc_arguments(parser)
    add_null_arguments(parser)
    add_gate_arguments(parser)
    parser.add_argument(
        "--datacube-version",
        help="Datacube version recorded in the output (default: inferred from --nwb-path)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    model = MODELS[args.model]
    if args.dt is not None:
        model = dataclass_replace(model, dt=args.dt)
    fit_session(
        args.nwb_path,
        args.session_id,
        args.output_dir,
        model=model,
        dropouts=() if args.no_dropouts else args.dropout,
        fit=FitConfig(max_iter=args.max_iter),
        cv=CVConfig(
            folds=args.folds,
            seed=args.fold_seed,
            split=args.cv_split,
        ),
        n_jobs=args.n_jobs,
        limit=args.limit,
        qc_column=args.qc_column,
        qc_filter=args.qc_filter,
        use_instruction_trials=args.use_instruction_trials,
        overwrite=args.overwrite,
        null=args.null,
        n_null=args.n_null,
        min_block_duration=args.min_block_duration,
        null_seed=args.null_seed,
        response_gates=gate_config_from_args(args),
        datacube_version=args.datacube_version,
    )


if __name__ == "__main__":
    main()
