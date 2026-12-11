# Quick start: install and fit the Dynamic Routing datacube

## 1. Install

You need git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv installs the right Python version (3.11) itself.

```bash
git clone https://github.com/corbennett/dr-gain_glm
cd dr-gain_glm
uv sync --frozen --extra dynamic-routing
```

This creates `.venv/` with the locked package versions. Run every command
below from the repository folder with `uv run --frozen`, or activate the
environment first (`source .venv/bin/activate`) and drop that prefix.

The NWB files are read from the public datacube cache on S3, so no
credentials are needed.

## 2. Fit sessions on one machine

`scripts/run_local.py` picks sessions from the datacube and fits each one. The
options below are the settings used for the published v0.0.305 fits:

```bash
uv run --frozen python scripts/run_local.py \
  --output-dir results/brainwide \
  --null random-blocks --n-null 1000 --min-block-duration 300 \
  --parallel-sessions 9 --n-jobs 8
```

`--parallel-sessions` sessions run at once, each with `--n-jobs` CPU workers.
Choose them so that their product is about your number of CPUs. A session takes
from 2 to 100 minutes with 8 workers (v0.0.305 sessions).

Each session writes `<output-dir>/<session_id>.json`. Progress is logged in
`<output-dir>/logs/` and `<output-dir>/run_status.jsonl`. If the run stops, run
the same command again: finished sessions are skipped and failed sessions are
retried. Add `--skip-failed` to stop retrying failed sessions.

Add `--dry-run` to any command to list the sessions and commands without
fitting anything.

## 3. Choose a subset of the datacube

Add these options to the command above.

| to fit | add | sessions (v0.0.305) |
|---|---|---|
| trained (brainwide) sessions that pass the behavior criterion | nothing (default) | 112 |
| all trained sessions | `--all-sessions` | 185 |
| context-naive sessions that pass the naive behavior criterion | `--session-type naive` | 33 |
| all context-naive sessions | `--session-type naive --all-sessions` | 46 |
| trained and naive together | `--session-type brainwide --session-type naive` | 145 |
| particular sessions | `--session-id 626791_2022-08-16 --session-id 690706_2023-11-28` | 2 |
| the first N sessions, for a test | `--limit 3` | 3 |
| another datacube version | `--datacube-version v0.0.301` | 111 |

To fit only some units in each session:

| to fit | add |
|---|---|
| a stricter drift cutoff (`is_qc_pass` already requires `activity_drift <= 0.2`) | `--qc-filter "is_qc_pass AND activity_drift <= 0.1"` |
| the first N units, for a test | `--unit-limit 5` |

A quick test of the whole pipeline (2 units of one session, a small null;
about 2 minutes):

```bash
uv run --frozen python scripts/run_local.py --output-dir results/test \
  --session-id 759434_2025-02-03 --unit-limit 2 \
  --null random-blocks --n-null 50 --n-jobs 2
```

Notes:

- **Sessions without eye tracking fail.** The default model needs pupil area,
  and 14 trained and 4 naive sessions have no eye-tracking data. They are
  recorded as `failed` in `run_status.jsonl`, so 98 trained and 32
  behavior-pass naive sessions are fitted.
- **Templeton sessions cannot be fitted.** They have no context switches, so
  the default model's context tests do not apply.

## 4. Fit on a SLURM cluster

`scripts/submit_slurm.py` takes the same options and submits one job per
session. Set the partition, CPUs, memory and time limit at the top of the
script. The jobs use the environment in `.venv/`.

```bash
uv run --frozen python scripts/submit_slurm.py \
  --output-dir /path/to/results/naive --session-type naive --all-sessions \
  --null random-blocks --n-null 1000 --min-block-duration 300 \
  --dry-run
```

Remove `--dry-run` to submit. Sessions that already have an output file are
skipped, so you can resubmit the same command to fill in failed jobs.

## 5. Fit a single session directly

```bash
uv run --frozen gain-glm-fit \
  --nwb-path s3://aind-scratch-data/dynamic-routing/cache/nwb/v0.0.305/626791_2022-08-16.nwb \
  --session-id 626791_2022-08-16 --output-dir results/single \
  --null random-blocks --n-null 1000 --min-block-duration 300 --n-jobs 8
```

## 6. Collect the results into tables

```bash
uv run --frozen gain-glm-consolidate \
  --fit-dir results/brainwide --output-dir results/brainwide/tables --unit-metadata
```

This writes:

- `gain_glm_units.parquet`: one row per unit, with fit quality, kernels,
  gains, dropout p-values, the early and late responsiveness gates, and the
  unit's area and QC metrics;
- `gain_glm_units_null_distributions.parquet`: each unit's null distributions;
- `gain_glm_sessions.csv`: one row per session, with its status (`fit`,
  `failed` or `missing`) and the code and data versions used.

Read the tables with polars or pandas, for example
`pl.read_parquet("results/brainwide/tables/gain_glm_units.parquet")`.
The [README](README.md) describes the model, the outputs and the gates in detail.
