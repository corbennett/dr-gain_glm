# gain-glm

To install the environment and fit the Dynamic Routing datacube, see
[QUICKSTART.md](QUICKSTART.md).

For area-by-area analyses of modality preference, baseline context preference,
target preference, expert/naive comparisons, and spatial segregation, see the
[context preference analysis guide](analyses/context_preferences/README.md).

`gain-glm` fits bilinear encoding models whose temporal kernels can be scaled
by trial-level variables such as context, value, attention, or arousal.

For predictor $p$ on trial $n$,

$$
y(t,n) = b_0 + \sum_p g_{p,n}(X_p * K_p)(t) + \epsilon(t,n)
$$

$$
g_{p,n} = g_{0,p} + \sum_v g_{v,p}V_{v,n}.
$$

The package separates four things that used to be mixed together:

1. `ModelSpec` declares the time grid, fitted rows, predictors, gains, groups,
   and default reduced-model comparisons.
2. `ModelData` supplies named arrays on one time grid.
3. `PreparedDesign` caches session-shared convolutional design matrices.
4. `EvaluationResult` contains one fit, grouped or trial-held-out CV, and any
   requested reduced-model comparisons.

Model specifications and prepared designs are immutable. Fitting one unit does
not modify anything reused by another unit.

## Installation

Install the numerical core:

```bash
pip install -e .
```

Install the Dynamic Routing/NWB workflow or plotting helpers when needed:

```bash
pip install -e '.[dynamic-routing,plot]'
```

## Define a model

Predictors refer to named data sources. A predictor lists its gains directly;
there is no separate `gain_modulated` flag or target list to keep synchronized.

```python
from gain_glm import Dropout, Event, Gain, ModelSpec, Signal

model = ModelSpec(
    predictors=(
        Event(
            "cue",
            window=(0.0, 1.0),
            n_basis=10,
            gains=("context",),
            groups=("stimulus",),
        ),
        Signal(
            "running",
            window=(-1.0, 1.0),
            n_basis=10,
            normalize="zscore",
            groups=("behavior",),
        ),
    ),
    gains=(Gain("context"),),
    name="cue_gain",
    dt=0.01,
    fit_window=(-0.5, 1.0),
    fit_events=("cue",),
    dropouts=(
        Dropout.gain("context", permutation_test=True),
        Dropout.gain_terms(
            "context",
            "cue",
            name="cue_context_gain",
            permutation_test=True,
        ),
        Dropout.group("behavior"),
        Dropout.predictors("running", name="running_only"),
    ),
)
```

`Event("cue", ...)` reads `data.events["cue"]`; `Signal("running", ...)`
reads `data.signals["running"]`; and `Gain("context")` reads
`data.trial_values["context"]`. Use `source="another_name"` when the model
term and input should have different names.

`dt` fixes the model's sampling interval. When `fit_window` is present,
`fit_events` names the event sources around which that window selects training
and scoring rows. These are separate from each predictor's `window`, which
defines the temporal support of its convolutional kernel. A window is specified
by the beginning of its first bin and the end of its final bin: on a grid with
spacing `dt`, `(0.0, 0.1)` selects bins beginning at 0, 0.025, 0.05, and 0.075
when `dt=0.025`. The final selected bin therefore ends at 0.1. A zero-width
window such as `(0.0, 0.0)` remains the shorthand for one bin.

## Supply data and prepare once

```python
from gain_glm import ModelData, TimedSignal, compile_design

data = ModelData(
    dt=0.01,
    trial_index=trial_index,       # length T, integer trial for every bin
    events={"cue": cue_times},    # times relative to bin zero
    signals={
        "running": TimedSignal(running_values, running_times),
    },
    trial_values={
        "context": context,       # one value per trial
    },
    cv_groups=block_index,         # optional: one outer-CV group per trial
)

prepared = compile_design(model, data)
```

Irregular continuous signals are interpolated onto bin centers by default.
Use `align="bin"` on a `Signal` to average samples within bins. Signals can be
centered or z-scored as part of their declaration. A signal can also declare
`orthogonalize_against="predictor_name"`. During preparation, that resampled
signal is residualized against the named signal before its temporal design
block is constructed. The least-squares projection is estimated on the
prepared fit rows after centering both signals, so the signal's mean is
preserved.

`compile_design` validates that `data.dt` matches `model.dt`, resolves the
model's event-anchored fit window, and validates all source names and dimensions
before doing an expensive fit. Its output can be reused for every target
recorded in the same session. Passing `fit_mask=` explicitly replaces the
model's declared fit window for that prepared design.

## Fit, cross-validate, and evaluate dropouts

```python
from gain_glm import CVConfig, FitConfig

result = prepared.evaluate(
    y,
    fit=FitConfig(
        regularizer="ridge",
        max_iter=100,
    ),
    cv=CVConfig(),
)

print(result.train_r2)
print(result.cv.r2)
print(result.cv.r2_per_fold)
print(result.dropouts["context"].delta_r2)
print(result.fit.gain_table())
kernel = result.fit.kernel("cue")
```

When `dropouts` is omitted, `evaluate()` uses the comparisons declared by the
model. Passing a nonempty `dropouts=` sequence overrides those defaults;
passing `dropouts=()` explicitly disables reduced-model comparisons.

Every requested dropout uses the same full-model CV folds and full-model fit
within each fold. This avoids recomputing CV, a fit summary, and each ΔR²
separately. Gain-only dropouts reuse that fold's selected gain penalty so the
comparison changes only the requested gain terms. Results include separate
convergence diagnostics for the final all-data fit, every full-model CV fold,
and every iterative reduced-model fold; the legacy top-level `converged` field
continues to describe only the final all-data fit.

Set `permutation_test=True` on a gain-only dropout to additionally run a
restricted trial-level shift test. For each outer fold, the reduced model is fit
without the requested gain coefficients. Its kernels are then frozen, and all
gain coefficients are fit once for each shifted version of the requested
gain's trial values. Only the gain terms selected by that dropout receive the
shifted values; all other gain and predictor inputs retain their observed
alignment.

The shift set includes shift zero, positive lags through half the first
eligible value block, and negative lags through half the last eligible value
block. With NumPy's roll convention, positive lags consume the first block's
left-edge support and negative lags consume the last block's right-edge
support. Edge blocks are measured after applying the evaluation mask. The test
removes those half-block edge windows so every lag is scored on the same
non-wrapping trials. This common window is used for both the
permutation-specific reduced fit and every shifted fit and held-out score; the
ordinary CV and dropout metrics still use the original evaluation mask.
`PermutationTestResult.valid_trials` and `omitted_trials` expose the exact
support.

For example, an exactly alternating schedule with 10 trials per block has the
11 shifts `[0, 1, 2, 3, 4, 5, -5, -4, -3, -2, -1]`. The shared window omits
the first and last 5 eligible trials, so a six-block session evaluates trials
6 through 55 in one-based numbering. The reported one-sided p-value is the
fraction of pooled held-out delta-R2 values at least as large as the shift-zero
value.

A one-column predictor that is constant within each trial can also request the
test, as in `Dropout.predictors("context_baseline", permutation_test=True)`.
In that case the reduced model omits the predictor, its gains are frozen, and
the kernels are fit once at each shifted alignment. The ordinary dropout
metrics remain the comparisons described below; permutation results are stored
separately on `DropoutResult.permutation`.

#### Random block-boundary null

Neighbouring shifts are near copies of the observed alignment (a one-trial
shift relabels only the trials next to each block switch), so the shift test
has little power and its smallest possible p-value is `1 / n_shifts`. As an
alternative, `evaluate` (and `PreparedDesign.evaluate`) accepts
`null=NullConfig(method="labels", labels=...)`, an `(n_labels, n_trials)`
array of pseudo trial values. Each label is scored exactly like a shifted
alignment (same frozen reduced fit, same penalty, same folds), but on every
eligible trial, because labels need no edge trimming. The p-value is
`(1 + #{null >= observed}) / (1 + n_labels)`, and `PermutationTestResult`
reports `method="labels"` with `shifts` holding label indices (0 = observed).
When the subproblem is Ridge, all labels are solved at once from per-trial
sufficient statistics, which is exact up to rounding and faster than the shift
loop. Lasso kernels, or a kernel penalty that would need inner CV, fall back to
one refit per label.

For Dynamic Routing, `random_block_contexts(session, n_labels=1000,
min_block_duration=300.0, seed=...)` draws alternating +1/-1 contexts with the
observed number of blocks. Block durations are uniform over all splits of the
task in which every block lasts at least `min_block_duration` seconds, and
trials are assigned by start time. Use the same labels for every unit of a
session; `random_block_null` wraps them in a `NullConfig`:

```python
null = random_block_null(session, 1000, min_block_duration=300.0, seed=0)
result = prepared.evaluate(y, null=null)
```

From the command line (and `scripts/submit_slurm.py`), pass `--null
random-blocks` with optional `--n-null`, `--min-block-duration` and
`--null-seed`. The seed defaults to a hash of the session id, and the session
JSON records the settings under `"null"`. To keep files small, serialized
results for a labels null contain only the pooled null curve, not per-fold
curves.

Do not drop pseudo-contexts that happen to resemble the true schedule: under
leave-one-block-out CV they are part of what keeps the test calibrated, and
excluding them (for example keeping only labels with |r| < 0.5 to the true
context) made the test anti-conservative on context-naive sessions.

### Current fitting procedure

The implementation separates preparation, parameter fitting, and held-out
evaluation. The details below describe the current behavior, including the
defaults.

#### Design rows and fitted rows

`compile_design` constructs each predictor block across all `data.n_time` time
bins. An event or continuous signal is shifted over its declared lag window and
projected onto its basis, producing one block $B_p$ with shape
`(n_time, n_basis)`. Trial values are also broadcast across all bins according
to `data.trial_index`. A target is not centered, standardized, or smoothed by
the core fitter; `y` is used as supplied.

The prepared `fit_mask` does not shorten these cached arrays. It selects rows
only when fitting and scoring. Consequently:

- preparation and prediction span the complete time grid;
- the full-data fit uses only selected rows;
- outer-CV training and test sets use only selected rows within their trials;
- `FittedModel.predict()` returns a prediction for every time bin; a target
  history array is also required when the model contains `History`.

Passing `mask=` directly to `fit()` or `evaluate()` replaces the prepared
`fit_mask`; the two masks are not automatically intersected.

`compile_design(..., row_mask=...)` provides an additional row-level filter
that is intersected with the model's fit mask. The Dynamic Routing adapter uses
this to exclude instruction-trial rows while retaining the shared session time
grid.

For predictor $p$, let

$$
d_p(t) = B_p(t)\beta_p
$$

be its kernel drive. The fitted prediction is

$$
\hat y(t) = b_0
+ \sum_{p\ \mathrm{without\ gains}} d_p(t)
+ \sum_{p\ \mathrm{with\ gains}}
\left[g_{0,p} + \sum_v g_{v,p}V_v(t)\right]d_p(t),
$$

where $V_v(t)$ is the value for the trial containing time bin $t$. Thus, if
a globally convolved event response crosses a trial boundary, its gain at each
row is the gain of the trial assigned to that row.

#### Alternating kernel and gain updates

The bilinear parameters are estimated by alternating linear regressions:

1. Gain offsets are initialized to one and trial-variable gain coefficients to
   zero. This makes every gain-modulated predictor initially enter with unit
   gain.
2. Holding gains fixed, the fitter constructs a kernel design whose columns
   are the predictor basis blocks multiplied by their current time-varying
   gains. It fits all kernel coefficients and an unpenalized intercept.
3. Each gain-modulated reconstructed kernel is divided by its Euclidean norm.
   Its gain offset and all of its trial-variable gain coefficients are
   multiplied by the same norm, preserving the prediction while fixing the
   otherwise arbitrary kernel/gain scale.
4. Holding the normalized kernels and intercept fixed, the fitter computes
   every predictor drive. The intercept and predictors without gains are
   treated as fixed offsets. Gain offsets and trial-variable gain coefficients
   are then fitted together with Ridge regression and no additional intercept.
5. Steps 2–4 repeat until convergence or `max_iter` is reached. Convergence is
   declared after every retained trial-variable gain coefficient changes by no
   more than `tol` for `patience` consecutive iterations. Gain offsets are not
   currently included in this convergence check. A model with no retained
   trial-variable gain coefficients finishes after one alternating update.
6. Finally, gains are refitted once against the final normalized kernels and
   intercept. This final refit reuses the gain alpha selected during the first
   gain update.

`FitConfig.regularizer` controls only the kernel regression:

- `"ridge"` uses an L2 penalty and is the default;
- `"lasso"` uses an L1 penalty and warm-starts later ALS iterations.

The gain regression always uses Ridge. Kernel basis coefficients are penalized
by the selected kernel regularizer; gain offsets and trial-variable gain
coefficients are Ridge-penalized. The overall model intercept is not.

For Ridge kernel fits, the implementation forms the concatenated base design
once per fit and caches cross-products grouped by the trial-level gain values
(and by inner fold when alpha selection is needed). Kernel updates, gain
updates, convergence metrics, and Ridge alpha comparisons then use those small
sufficient-statistic matrices instead of rebuilding time-bin-level designs.
This is algebraically equivalent to the dense Ridge ALS procedure. Lasso fits
continue to use the dense design because L1 regression cannot be recovered
from these cross-products alone.

#### Automatic alpha selection

`kernel_alpha` and `gain_alpha` are regularization strengths, not optimization
learning rates. Supplying either value skips automatic selection for that
parameter. When a value is `None`, the fitter searches `FitConfig.alphas`
(25 values from $10^{-3}$ through $10^3$ by default) during the first
corresponding ALS update and then holds the selected value fixed.

`FitConfig.inner_cv_folds` controls the number of folds used by the
inner alpha selector. It is separate from the outer CV configured by
`CVConfig`. Inner folds are trial-aware: all time bins from a
trial are assigned to the same inner training or validation fold. With
`inner_cv_folds=None`, five trial folds are used; an integer such as `5`
changes the number of trial folds. At least that many training trials must be
available. Automatic Ridge alpha selection uses validation mean squared error;
Lasso uses its usual validation mean squared error as well.

The outer model evaluation also keeps complete trials together. The two levels
therefore differ in purpose, but neither level splits the bins of one trial
across training and validation.

#### Full fit and outer-CV evaluation

`evaluate()` first fits one model to all selected rows and reports its training
R². With the default `CVConfig(split="auto")`, data that supply per-trial
`ModelData.cv_groups` use leave-one-group-out CV. Every selected trial in one
group is held out together. `CVConfig(split="groups")` requires those labels,
while `CVConfig(split="trials")` explicitly selects the original trial K-fold
behavior: unique trial IDs are optionally permuted using `CVConfig.seed` and
divided into `CVConfig.folds` groups. No mode splits the bins of one trial
between training and test sets.

Grouped results report `CVResult.split == "groups"` and identify the group held
out by each fold in `CVResult.held_out_groups`. Serialized summaries expose the
same metadata as `cv_split` and `cv_held_out_groups`. `CVConfig.folds` and
`CVConfig.seed` apply only to trial K-fold CV.

Each outer training fold runs a new ALS fit and therefore selects its own
regularization strengths when they were not explicitly supplied. R² is
computed on the selected test rows of that fold. `CVResult.r2` is the
unweighted mean of the per-fold R² values.

With a `History` predictor, the history design is generated from the complete
target before rows are selected. `CVConfig(gap_history=True)` removes boundary
rows whose requested history reaches across the outer train/test assignment;
the default is `False`.

### Reduced-model semantics

The automatic refitting rule is based on what is removed:

- Gain-only dropout: retain the full model's fold-specific kernels and
  intercept, then independently refit the reduced gain coefficients. This asks
  for the incremental gain contribution conditional on the learned response
  shapes. The reduced gain fit reuses the full model fold's selected Ridge
  alpha, including when `gain_alpha=None` was selected automatically.
- Predictor-specific gain dropout: `Dropout.gain_terms()` removes one gain's
  coefficients only from the selected predictors, then performs the same
  fixed-kernel gain refit. Gain offsets and every unselected gain coefficient
  remain in the reduced model.
- Predictor or group dropout: fully refit the reduced bilinear model. Remaining
  kernels, gains, and the intercept may adapt, and automatically selected
  regularization strengths are chosen independently for that reduced fit.
- Mixed gain and predictor dropout: fully refit the reduced model.

Use `Dropout.gain("context", refit="full")` to ask the alternative scientific
question in which all remaining parameters adapt after removing a gain.

Each `DropoutResult` records the resolved predictor names, gain names, refit
strategy, reduced R², and ΔR² for every fold. It also reports
`reduced_r2_pooled` and `delta_r2_pooled`, computed by pooling all held-out
residuals and normalizing them once against the TSS of all held-out targets.
The full model's corresponding score is `result.cv.r2_pooled` (serialized as
`cv_r2_pooled`). The existing `r2` and `delta_r2` fields remain the unweighted
means of the fold-specific scores.

For every outer fold, reduced models are evaluated on the same test rows as the
full model. The reported per-fold quantity is

$$
\Delta R^2 = R^2_{\mathrm{full}} - R^2_{\mathrm{reduced}}.
$$

## Model variants

A model variant changes the full hypothesis; a dropout tests terms nested in a
given full hypothesis. Immutable transforms preserve the model's declared
dropouts. If a transform removes terms referenced by a dropout, pass the
compatible comparison set explicitly:

```python
no_behavior = model.without_group(
    "behavior",
    name="no_behavior",
    dropouts=tuple(
        dropout
        for dropout in model.dropouts
        if dropout.name not in {"behavior", "running_only"}
    ),
)

long_cue = model.replace(
    "cue",
    window=(0.0, 2.0),
    n_basis=20,
)
```

## Dynamic Routing workflow

The experiment-specific NWB schema and default model library live in one
module:

```python
from gain_glm import CVConfig
from gain_glm.dynamic_routing import DEFAULT_MODEL, load_session, prepare

session = load_session(nwb_path, DEFAULT_MODEL)
prepared = prepare(session, DEFAULT_MODEL)

result = prepared.evaluate(
    y,
    cv=CVConfig(),
)
```

`load_session` inspects the model's event, signal, fit-event, and gain sources
and reads only the corresponding NWB streams. Pass multiple models as
additional arguments to load their union once for model comparisons.

For Dynamic Routing sessions, the 25 ms grid is constructed independently in
each trial with `stim_start_time` as an exact bin edge. Any partial interval of
less than one bin at the beginning or end of a trial is discarded. Spike
targets and continuous signals are sampled on those aligned bins, and temporal
convolutions are reset at trial boundaries so no lagged value crosses between
concatenated trials. `SessionData.bin_starts` records the absolute start time of
every retained row. The adapter also identifies context blocks as contiguous
runs of `is_vis_rewarded` and stores their indices in `ModelData.cv_groups`.
Consequently, the default outer evaluation leaves out each complete context
block—normally six folds. Use `CVConfig(split="trials", folds=5, seed=0)` only
when a trial-level comparison is specifically desired.

Available full-model declarations are exposed through `MODELS`:

- `default`
- `no_face`
- `no_hit_long_stim`
- `all_response`
- `only_baseline`

The Dynamic Routing `default` model represents each stimulus with separate
early (0–0.1 s) and late (0.1–1 s) kernels, both modulated by context. Its
default dropouts compare the context gain on all early stimulus kernels and on
all late stimulus kernels separately, as well as on reward and lick predictors;
they also include the context-baseline comparison. The whole-context-gain
dropout is not included in the current defaults.

Fit a complete session from the command line:

```bash
gain-glm-fit \
  --nwb-path s3://path/session.nwb \
  --session-id 668755_2023-08-31 \
  --output-dir results \
  --model default \
  --dt 0.025
```

Omitting `--dropout` uses the selected model's declared comparisons. Providing
one or more `--dropout` arguments replaces them for that run; `--no-dropouts`
disables them. Omitting `--dt` uses the selected model's declared time-bin
width. The default `--cv-split auto` uses the context-block groups supplied by
the Dynamic Routing adapter. Set `--cv-split trials` to use `--folds` trial
folds; in that mode, omitting `--fold-seed` leaves trials in trial-ID order,
while supplying an integer reproducibly randomizes whole trials among folds.
Instruction trials are excluded by default; add `--use-instruction-trials` to
include them.

Unit selection defaults to the boolean `is_qc_pass` column. Use `qc_column=`
in Python or `--qc-column` on the command line to select another boolean column.
To combine criteria across columns, pass `qc_filter` to `qc_unit_ids`,
`fit_session`, or `compare_models`:

```python
import polars as pl
from gain_glm.dynamic_routing import qc_unit_ids

unit_ids = qc_unit_ids(
    nwb_path,
    qc_filter=(
        (pl.col("amplitude_cutoff") <= 0.1)
        & (pl.col("isi_violations_ratio") <= 0.5)
        & (pl.col("presence_ratio") >= 0.7)
        & (pl.col("activity_drift") <= 0.2)
    ),
)
```

`qc_filter` also accepts a SQL expression string. The same syntax is available
as `--qc-filter` in `gain-glm-fit`, `scripts/compare_models.py`, and
`scripts/submit_slurm.py`, for example:

```bash
gain-glm-fit \
  --nwb-path s3://path/session.nwb \
  --session-id 668755_2023-08-31 \
  --output-dir results-custom-qc \
  --qc-filter 'amplitude_cutoff <= 0.1 AND isi_violations_ratio <= 0.5 AND presence_ratio >= 0.7 AND activity_drift <= 0.2'
```

A custom filter **replaces** the boolean QC column check; include `is_qc_pass`
in the expression if both are required. Expressions can also use OR conditions
and parentheses. Units labeled `noise` are still excluded, and null filter
results do not pass. Filtering happens before the unit limit. Explicit
`unit_ids` in `compare_models` bypass QC selection. Existing session outputs
are skipped unless `--overwrite` is supplied, so use a new output directory
or overwrite when changing QC criteria.

The session result JSON includes `runtime_seconds`, recording the total elapsed
wall-clock time for the session fit. It also records how the fit was made:

- `provenance`: the gain-glm version and git commit (`dirty` is true if the
  checkout had uncommitted changes), Python and package versions (including
  lazynwb and dr-datacube), the NWB path, the datacube version (pass
  `--datacube-version`, otherwise it is read from the NWB path), the start time,
  the host and any SLURM job id;
- `settings`: the unit selection (QC column or filter, unit limit, number of
  units), and the fit, CV and dropout configurations;
- `session_summary`: numbers of trials, included trials, context blocks, model
  rows and fitted rows, and the task duration.

### Stimulus-responsiveness gates

A context gain on a stimulus kernel is only interpretable when the unit has a
stimulus response for the gain to scale. `gain-glm-fit` therefore also writes
two context-blind gates for every unit, under
`units[<unit_id>]["response_gates"]` (`early` and `late`). The settings are
recorded once in the top-level `response_gates` field.

| | early gate (`gate_E`) | late gate (`gate_L`) |
|---|---|---|
| response window | 0–0.1 s | 0.1–0.5 s (the late kernel) |
| spike budget | ≥ 50 spikes in the window, summed over trials | same |
| response test | per stimulus (V+, V−, A+, A−; ≥ 10 trials), two-sided one-sample t-test of the evoked rate (window rate − rate in −0.5–0 s) against 0, with **both contexts pooled**; unit p = min(1, 4 × min over stimuli); responsive if p < 0.05 | same |
| `gate` | spike budget **and** responsive | same |

Trials are the model's included stimulus trials (instruction trials are
excluded by default), and spikes are counted on the model's stimulus-aligned
grid. Increases and decreases both count. The gates do not use context, so
selecting units with them does not bias the context-gain tests. Report the
early-gain dropout only for units with `gate_E`: on context-naive sessions this
gate cuts the early-gain false-discovery rate from about 26% to 8% at p ≤ 0.01.

In Python, use `gain_glm.responsiveness.session_response_gates(session,
targets, GateConfig(...))`. On the command line, `--gate-min-spikes` and
`--gate-alpha` change the thresholds, and `--no-response-gates` skips the gates.

Model comparison and SLURM launchers are in `scripts/` and take model names as
arguments instead of requiring source edits.

Sessions are selected with `gain_glm.sessions.select_sessions`, which joins the
published dr-datacube session catalog with the NWB files in the public cache of
one datacube version. It returns each session's set (`brainwide`, `naive` or
`templeton`), its behavior-pass flag and its NWB path.

The SLURM launcher submits one job per selected session. It forwards the same
model, time-grid, CV, QC, null and gate options to every job:

```bash
python scripts/submit_slurm.py \
  --session-type brainwide \
  --null random-blocks --n-null 1000 --min-block-duration 300 \
  --output-dir results/brainwide \
  --dry-run
```

`--session-type` is repeatable (default `brainwide`). `--all-sessions` includes
sessions that fail their set's behavior criterion (for example, all naive
sessions). `--datacube-version` chooses the NWB files (default: dr-datacube's
default version), and `--session-id` restricts the run to named sessions.
Sessions with an existing output file are skipped. Remove `--dry-run` to submit
the jobs. The launcher then writes `run_params.json`, plus a timestamped copy,
with the arguments, the selected sessions and their NWB paths, the model, the
gate settings and the code and package versions.

Without SLURM, `scripts/run_local.py` fits the same sessions with the same
options on one machine, `--parallel-sessions` at a time with `--n-jobs`
workers each:

```bash
python scripts/run_local.py --output-dir results/brainwide \
  --null random-blocks --n-null 1000 --min-block-duration 300 \
  --parallel-sessions 9 --n-jobs 8
```

Each session is logged to `logs/<session>.log`, and its outcome (`fit` or
`failed`, with the last log line as the error) is appended to
`run_status.jsonl`. Rerunning the command resumes: fitted sessions are
skipped, and failed sessions are retried unless `--skip-failed` is given.

`gain-glm-consolidate` turns a directory of session outputs into analysis
tables:

```bash
gain-glm-consolidate --fit-dir results/brainwide --output-dir results/brainwide/tables \
  --unit-metadata
```

It writes:

- `gain_glm_units.parquet`: one row per unit, with the fit metrics, kernels
  (`kernel_<predictor>`), gains (`gain_<predictor>_<offset|context>`), each
  dropout and its permutation test (`<dropout>_dropout_*`,
  `<dropout>_dropout_permutation_*`) and the responsiveness gates
  (`early_response_gate`, `early_response_p`, ... and the same for `late`);
- `gain_glm_units_null_distributions.parquet`: each unit's null distribution
  of pooled held-out ΔR² for every permutation dropout (index 0 is the
  observed context);
- `gain_glm_sessions.csv`: one row per session with its status (`fit`, or
  `failed` with the error from `run_status.jsonl`, or `missing`), null, gate
  settings, session summary and provenance;
- `kernel_axes.json`: the lag of each kernel element.

`session_type` and `is_behavior_pass` come from the launcher's
`run_params.json`. `--unit-metadata` adds area, CCF coordinates and QC metrics
(including `activity_drift`) from each session's NWB `/units` table, plus
`subject_id` and an `area` column that pools SCiw, SCig and SCdg into SCm. Column
names match earlier consolidated tables.
`<dropout>_dropout_permutation_p_value_significant` is the nominal,
uncorrected p < 0.05. To label cells, use the responsiveness gate and a
calibrated threshold instead.

## Spike history

History is an explicit predictor rather than a constructor option:

```python
from gain_glm import History

model_with_history = model.add(
    History(window=(0.01, 1.0), n_basis=10),
)
```

Use `CVConfig(gap_history=True)` to remove fold-boundary rows whose history
would include target values from the other side of a train/test boundary.

## Repository layout

```text
src/gain_glm/
    model.py             public specifications and fitted results
    data.py              named inputs and time-grid helpers
    design.py            validation and design compilation
    _solver.py           private ALS implementation
    evaluation.py        CV and reduced-model comparisons
    dynamic_routing.py   NWB adapter and default model declarations
    responsiveness.py    context-blind stimulus-responsiveness gates
    batch.py             multi-unit fitting, comparison, and CLI
    sessions.py          Dynamic Routing session selection (dr-datacube)
    launch.py            shared code for the multi-session launchers
    consolidate.py       session outputs -> unit, null and session tables
    provenance.py        code, package and data versions of each fit
    plotting.py          optional plotting helpers

scripts/                 comparison and cluster entry points
examples/                small runnable examples
tests/                   numerical and API tests
```

Run the synthetic example and tests from a checkout:

```bash
python examples/synthetic.py
python -m unittest discover -s tests -v
```
