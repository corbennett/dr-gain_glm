"""Consolidate ``gain-glm-fit`` session outputs into analysis tables.

``gain-glm-consolidate --fit-dir <fits> --output-dir <tables>`` reads every
``<session>.json`` in ``<fits>`` and writes:

``gain_glm_units.parquet``
    One row per unit: fit metrics (``train_r2``, ``cv_r2``, ``cv_r2_pooled``,
    per-fold lists, convergence), kernels (``kernel_<predictor>``, list columns
    in lag-bin space), gains (``gain_<predictor>_<offset|context>``), every
    dropout (``<dropout>_dropout_<field>``) and its permutation test
    (``<dropout>_dropout_permutation_<field>``, including ``p_value`` and the
    median and 95th percentile of the null), and the responsiveness gates
    (``<window>_response_gate``, ``<window>_responsive``, ``<window>_response_p``,
    ``<window>_response_n_spikes``, ``<window>_response_n_trials``, and per
    stimulus ``<window>_response_p_<stimulus>`` and ``<window>_evoked_hz_<stimulus>``).
    ``session_type`` and ``is_behavior_pass`` are added when a launcher's
    ``run_params*.json`` is in ``<fits>``. With ``--unit-metadata``, unit
    metadata from each session's NWB ``/units`` table is added
    (``UNIT_METADATA``: area, CCF coordinates, QC metrics including
    ``activity_drift``), with ``subject_id`` and an ``area`` column that pools
    the deep superior-colliculus layers into SCm (``AREA_POOLS``).
``gain_glm_units_null_distributions.parquet``
    Per unit and permutation dropout, the pooled held-out ΔR² of every null
    alignment, ``<dropout>_dropout_permutation_delta_r2_pooled_per_label``:
    index 0 is the observed context, the rest are the null (pseudo-contexts, or
    shifted labels for the shift null, whose shifts are stored alongside).
``gain_glm_sessions.csv``
    One row per session: fitted sessions with their null, gate settings,
    session summary and provenance; sessions listed by a launcher but without
    output, with status ``failed`` (and the error from ``run_status.jsonl``)
    or ``missing``.
``kernel_axes.json``
    For each model and kernel column, the lag of each kernel element.

Column names match the consolidated tables of Code Ocean runs 73067acc and
b7581668. ``<dropout>_dropout_permutation_p_value_significant`` is the nominal,
uncorrected p < 0.05; for cell labels, use a gate and a calibrated threshold.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

UNITS_FILE = "gain_glm_units.parquet"
NULLS_FILE = "gain_glm_units_null_distributions.parquet"
SESSIONS_FILE = "gain_glm_sessions.csv"
AXES_FILE = "kernel_axes.json"

SCALARS = ("model", "train_r2", "cv_r2", "cv_r2_pooled", "cv_split", "n_iter",
           "converged", "final_converged", "cv_converged", "intercept")  # fmt: skip
LISTS = (
    "cv_r2_per_fold",
    "cv_held_out_groups",
    "n_iter_per_fold",
    "cv_converged_per_fold",
)
CONVERGENCE = ("relative_mse_change", "relative_prediction_change",
               "relative_gain_change", "max_abs_gain_change")  # fmt: skip
DROPOUT_FIELDS = ("refit", "permutation_test", "reduced_r2", "reduced_r2_per_fold",
                  "reduced_r2_pooled", "delta_r2", "delta_r2_per_fold", "delta_r2_pooled",
                  "metric_converged", "metric_converged_per_fold",
                  "reduced_converged_per_fold")  # fmt: skip
PERMUTATION_FIELDS = ("kind", "method", "n_unique_shifts", "n_null", "p_value",
                      "observed_delta_r2", "observed_delta_r2_pooled", "reduced_r2_per_fold",
                      "reduced_r2_pooled", "reduced_converged_per_fold")  # fmt: skip
UNIT_METADATA = ("structure", "location", "ccf_ap", "ccf_dv", "ccf_ml",
                 "electrode_group_name", "peak_channel", "firing_rate", "presence_ratio",
                 "isi_violations_ratio", "amplitude_cutoff", "activity_drift", "snr",
                 "decoder_label", "decoder_probability", "is_qc_pass")  # fmt: skip
AREA_POOLS = {"SCm": ("SCiw", "SCig", "SCdg")}


def _nan(values) -> list[float]:
    return [float("nan") if x is None else float(x) for x in values]


def _gate_columns(gates: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"response_n_spikes_baseline": gates.get("n_spikes_baseline")}
    for window, g in gates.items():
        if not isinstance(g, dict):
            continue
        row[f"{window}_response_gate"] = g["gate"]
        row[f"{window}_responsive"] = g["responsive"]
        row[f"{window}_response_p"] = g["response_p"]
        row[f"{window}_response_n_spikes"] = g["n_spikes"]
        row[f"{window}_response_n_trials"] = g["n_trials"]
        for stimulus, p in g["response_p_per_stimulus"].items():
            row[f"{window}_response_p_{stimulus}"] = p
        for stimulus, hz in g["evoked_hz_per_stimulus"].items():
            row[f"{window}_evoked_hz_{stimulus}"] = hz
    return row


def flatten_unit(session_id: str, unit_id: str, u: dict) -> tuple[dict, dict]:
    """One unit of a session JSON -> (units-table row, null-table row)."""
    r: dict[str, Any] = {"session_id": session_id, "unit_id": unit_id}
    for k in SCALARS + LISTS:
        r[k] = u.get(k)
    for k in CONVERGENCE:
        r[f"final_{k}"] = (u.get("final_convergence") or {}).get(k)
    for p, kernel in u["kernels"].items():
        r[f"kernel_{p}"] = [float(x) for x in kernel]
    for p, gains in u["gain_table"].items():
        for g, v in gains.items():
            r[f"gain_{p}_{g}"] = float(v)
    n: dict[str, Any] = {"session_id": session_id, "unit_id": unit_id}
    for d, res in u["dropouts"].items():
        pre = f"{d}_dropout"
        r[f"{pre}_predictors"] = [str(x) for x in res["predictors"]]
        r[f"{pre}_gains"] = [str(x) for x in res["gains"]]
        r[f"{pre}_gain_terms"] = [[str(a) for a in t] for t in res["gain_terms"]]
        for k in DROPOUT_FIELDS:
            r[f"{pre}_{k}"] = res.get(k)
        perm = res.get("permutation")
        if perm is None:
            continue
        for k in PERMUTATION_FIELDS:
            r[f"{pre}_permutation_{k}"] = perm.get(k)
        for k in ("eligible", "valid", "omitted"):
            r[f"{pre}_permutation_n_{k}_trials"] = len(perm[f"{k}_trials"])
        p = perm["p_value"]
        r[f"{pre}_permutation_p_value_significant"] = (
            None if p is None else bool(p < 0.05)
        )
        curve = np.asarray(_nan(perm["delta_r2_pooled_per_shift"]))
        null = curve[1:][np.isfinite(curve[1:])]  # index 0 is the observed context
        r[f"{pre}_permutation_null_median_delta_r2_pooled"] = (
            float(np.median(null)) if null.size else None
        )
        r[f"{pre}_permutation_null_q95_delta_r2_pooled"] = (
            float(np.quantile(null, 0.95)) if null.size else None
        )
        n[f"{pre}_permutation_delta_r2_pooled_per_label"] = curve.tolist()
        if perm.get("shifts") is not None:
            n[f"{pre}_permutation_shifts"] = [int(s) for s in perm["shifts"]]
    if u.get("response_gates"):
        r.update(_gate_columns(u["response_gates"]))
    return r, n


def session_record(payload: dict, path: Path) -> dict[str, Any]:
    """Session-table row of one session JSON."""
    meta: dict[str, Any] = {
        k: payload.get(k)
        for k in (
            "session_id",
            "model",
            "dt",
            "use_instruction_trials",
            "runtime_seconds",
        )
    }
    meta["status"] = "fit"
    meta["fit_window"] = json.dumps(payload.get("fit_window"))
    meta["n_units_fit"] = len(payload["units"])
    meta.update({f"null_{k}": v for k, v in (payload.get("null") or {}).items()})
    meta["response_gates"] = json.dumps(payload.get("response_gates"))
    meta.update(payload.get("session_summary") or {})
    settings = payload.get("settings") or {}
    for k in ("qc_column", "qc_filter", "unit_limit"):
        meta[k] = settings.get(k)
    prov = payload.get("provenance") or {}
    for k in ("nwb_path", "datacube_version", "started_at_utc", "host", "slurm_job_id",
              "gain_glm_version"):  # fmt: skip
        meta[k] = prov.get(k)
    meta["gain_glm_commit"] = (prov.get("gain_glm") or {}).get("commit")
    meta["gain_glm_dirty"] = (prov.get("gain_glm") or {}).get("dirty")
    for package in ("lazynwb", "dr-datacube"):
        meta[package.replace("-", "_")] = (prov.get("packages") or {}).get(package)
    meta["json_path"] = str(path)
    return meta


def _flatten_session(args: tuple[str, str]) -> dict[str, Any]:
    path, parts = Path(args[0]), Path(args[1])
    payload = json.loads(path.read_text())
    sid = payload["session_id"]
    rows, nulls = zip(
        *(flatten_unit(sid, uid, u) for uid, u in payload["units"].items())
    )
    pl.DataFrame(list(rows), infer_schema_length=None).write_parquet(
        parts / f"{sid}.units.parquet"
    )
    pl.DataFrame(list(nulls), infer_schema_length=None).write_parquet(
        parts / f"{sid}.nulls.parquet"
    )
    return session_record(payload, path)


def _normalize_schema(units: pl.DataFrame) -> pl.DataFrame:
    """Give term-list and per-fold columns a stable type when every value is empty/None."""
    casts = {}
    for c, t in units.schema.items():
        if c.endswith(("_dropout_predictors", "_dropout_gains")):
            casts[c] = pl.List(pl.String)
        elif c.endswith("_dropout_gain_terms"):
            casts[c] = pl.List(pl.List(pl.String))
        elif c.endswith("reduced_converged_per_fold") and t in (
            pl.Null,
            pl.List(pl.Null),
        ):
            # gain-only dropouts reuse the full-model kernels: no reduced refit
            casts[c] = pl.List(pl.Boolean)
    return units.with_columns(pl.col(c).cast(t) for c, t in casts.items())


def expected_sessions(fit_dir: Path) -> pl.DataFrame | None:
    """Sessions listed by launchers (``run_params*.json``), latest record first."""
    rows: dict[str, dict] = {}
    for path in sorted(Path(fit_dir).glob("run_params*.json")):
        for row in json.loads(path.read_text()).get("sessions") or []:
            rows[row["session_id"]] = row
    if not rows:
        return None
    return pl.DataFrame(list(rows.values()), infer_schema_length=None)


def kernel_axes(models: set[tuple[str, float]]) -> dict[str, Any]:
    from .design import _lags
    from .dynamic_routing import MODELS
    from .model import Event, Signal

    out: dict[str, Any] = {}
    for name, dt in sorted(models):
        if name not in MODELS:
            out[name] = {
                "dt_s": dt,
                "error": "model not in gain_glm.dynamic_routing.MODELS",
            }
            continue
        model = dataclass_replace(MODELS[name], dt=dt)
        predictors = {}
        for p in model.predictors:
            lags = _lags(p.window, dt)
            predictors[p.name] = {
                "column": f"kernel_{p.name}",
                "type": "event" if isinstance(p, Event) else "signal" if isinstance(p, Signal) else type(p).__name__,
                "source": p.source,
                "window_s": list(p.window),
                "n_basis": p.n_basis,
                "basis": getattr(p, "basis", None),
                "gains": list(p.gains),
                "n_lags": int(lags.size),
                "lag_bin_start_s": [round(float(x) * dt, 6) for x in lags],
            }  # fmt: skip
        out[name] = {
            "dt_s": dt,
            "note": "kernel element k applies at lag_bin_start_s[k] after the event",
            "predictors": predictors,
        }
    return out


def pool_area(structure: pl.Expr) -> pl.Expr:
    expr = structure
    for area, parts in AREA_POOLS.items():
        expr = pl.when(structure.is_in(parts)).then(pl.lit(area)).otherwise(expr)
    return expr


def add_unit_metadata(
    units: pl.DataFrame,
    sessions: pl.DataFrame,
    nwb_path_template: str | None = None,
    columns: tuple[str, ...] = UNIT_METADATA,
) -> pl.DataFrame:
    """Join unit metadata from each session's NWB ``/units`` table."""
    from .dynamic_routing import unit_metadata

    frames = []
    for row in sessions.filter(pl.col("status") == "fit").iter_rows(named=True):
        sid = row["session_id"]
        path = row.get("nwb_path") or (
            nwb_path_template.format(session_id=sid) if nwb_path_template else None
        )
        if path is None:
            raise ValueError(
                f"{sid}: no NWB path in the output or run_params; pass --nwb-path-template"
            )
        frames.append(unit_metadata(path, columns))
    meta = pl.concat(frames, how="diagonal_relaxed")
    missing = set(units["unit_id"]) - set(meta["unit_id"])
    if missing:
        raise ValueError(f"{len(missing)} units not found in the NWB /units tables")
    joined = units.join(meta, on="unit_id", how="left", validate="1:1")
    extra = [
        pl.col("session_id")
        .str.split("_")
        .list.first()
        .cast(pl.Int64)
        .alias("subject_id")
    ]
    if "structure" in meta.columns:
        extra.append(pool_area(pl.col("structure")).alias("area"))
    return joined.with_columns(extra)


def consolidate(
    fit_dir: str | Path,
    output_dir: str | Path,
    *,
    unit_metadata: bool = False,
    nwb_path_template: str | None = None,
    workers: int = 4,
    scalars_csv: bool = False,
) -> dict[str, Path]:
    """Write the tables described in the module docstring; return their paths."""
    fit_dir, output_dir = Path(fit_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in fit_dir.glob("*.json") if not p.name.startswith("run_params")
    )
    if not files:
        raise FileNotFoundError(f"no session outputs in {fit_dir}")
    parts = output_dir / ".consolidate_parts"
    parts.mkdir(exist_ok=True)
    try:
        jobs = [(str(f), str(parts)) for f in files]
        if workers > 1:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                min(workers, len(jobs)), mp_context=context
            ) as pool:
                records = list(pool.map(_flatten_session, jobs))
        else:
            records = [_flatten_session(job) for job in jobs]
        sids = [r["session_id"] for r in records]
        units = pl.concat(
            [pl.read_parquet(parts / f"{s}.units.parquet") for s in sids],
            how="diagonal_relaxed",
        )
        nulls = pl.concat(
            [pl.read_parquet(parts / f"{s}.nulls.parquet") for s in sids],
            how="diagonal_relaxed",
        )
    finally:
        shutil.rmtree(parts, ignore_errors=True)
    units = _normalize_schema(units)
    if units.select("session_id", "unit_id").unique().height != units.height:
        raise ValueError("duplicate (session_id, unit_id) rows")

    sessions = pl.DataFrame(records, infer_schema_length=None)
    expected = expected_sessions(fit_dir)
    if expected is not None:
        launcher_cols = [
            c
            for c in ("session_type", "is_behavior_pass", "nwb_path")
            if c in expected.columns
        ]
        sessions = sessions.join(
            expected.select("session_id", *launcher_cols),
            on="session_id",
            how="left",
            suffix="_launcher",
        )
        if "nwb_path_launcher" in sessions.columns:
            sessions = sessions.with_columns(
                pl.coalesce("nwb_path", "nwb_path_launcher").alias("nwb_path")
            ).drop("nwb_path_launcher")
        absent = expected.filter(~pl.col("session_id").is_in(sids))
        if absent.height:
            from .launch import last_status

            status = last_status(fit_dir)
            absent = absent.select("session_id", *launcher_cols).with_columns(
                status=pl.col("session_id").map_elements(
                    lambda s: status.get(s, {}).get("status", "missing"),
                    return_dtype=pl.String,
                ),
                error=pl.col("session_id").map_elements(
                    lambda s: status.get(s, {}).get("error"), return_dtype=pl.String
                ),
            )
            sessions = pl.concat([sessions, absent], how="diagonal_relaxed")
        flags = [
            c for c in ("session_type", "is_behavior_pass") if c in sessions.columns
        ]
        units = units.join(
            sessions.select("session_id", *flags), on="session_id", how="left"
        )
    sessions = sessions.sort("session_id")

    if unit_metadata:
        units = add_unit_metadata(units, sessions, nwb_path_template)
    lead = [c for c in ("session_id", "unit_id", "subject_id", "session_type", "is_behavior_pass",
                        "area", *UNIT_METADATA) if c in units.columns]  # fmt: skip
    units = units.select(lead + [c for c in units.columns if c not in lead]).sort(
        "session_id", "unit_id"
    )
    nulls = nulls.sort("session_id", "unit_id")

    out = {
        "units": output_dir / UNITS_FILE,
        "nulls": output_dir / NULLS_FILE,
        "sessions": output_dir / SESSIONS_FILE,
        "kernel_axes": output_dir / AXES_FILE,
    }
    units.write_parquet(out["units"], compression="zstd")
    nulls.write_parquet(out["nulls"], compression="zstd")
    sessions.write_csv(out["sessions"])
    models = {(r["model"], r["dt"]) for r in records}
    out["kernel_axes"].write_text(json.dumps(kernel_axes(models), indent=1) + "\n")
    if scalars_csv:
        out["scalars"] = output_dir / "gain_glm_units_scalars.csv"
        scalar = [
            c
            for c, t in units.schema.items()
            if not isinstance(t, (pl.List, pl.Array, pl.Struct))
        ]
        units.select(scalar).write_csv(out["scalars"])
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fit-dir", required=True, help="Directory of <session>.json outputs"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--unit-metadata",
        action="store_true",
        help="Add unit metadata from each session's NWB /units table",
    )
    parser.add_argument(
        "--nwb-path-template",
        help="NWB path for outputs that do not record one, e.g. "
        "s3://aind-scratch-data/dynamic-routing/cache/nwb/v0.0.305/{session_id}.nwb",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--scalars-csv", action="store_true", help="Also write scalar columns as CSV"
    )
    args = parser.parse_args(argv)
    out = consolidate(
        args.fit_dir,
        args.output_dir,
        unit_metadata=args.unit_metadata,
        nwb_path_template=args.nwb_path_template,
        workers=args.workers,
        scalars_csv=args.scalars_csv,
    )
    units = pl.scan_parquet(out["units"]).select(pl.len()).collect().item()
    sessions = pl.read_csv(out["sessions"])
    print(
        f"{units} units; sessions: {dict(sessions['status'].value_counts().iter_rows())}"
    )
    for path in out.values():
        print(path)


if __name__ == "__main__":
    main()
