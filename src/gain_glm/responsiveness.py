"""Context-blind stimulus-responsiveness gates for the Dynamic Routing gain GLM.

A context-gain dropout only means something when the unit has a stimulus
response for the gain to scale. The early (``gate_E``) and late (``gate_L``)
gates select those units, without looking at context:

* **spike budget**: at least ``min_spikes`` spikes in the response window,
  summed over all included stimulus trials;
* **response**: for each stimulus (V+, V-, A+, A-) with at least
  ``min_trials`` trials, a two-sided one-sample t-test of the per-trial evoked
  rate, ``window rate - baseline rate`` (spikes/s), against zero. Trials from
  both contexts are pooled. The unit's response p-value is
  ``min(1, n_stimuli * min_s p_s)``, Bonferroni over the stimuli of
  ``STIMULUS_EVENTS``. The unit is responsive if this is below ``alpha``.

``gate = (n_spikes >= min_spikes) and (response_p < alpha)``. Increases and
decreases in rate both count as responses.

Defaults are the gates used to calibrate the random-block context tests
(Code Ocean runs a5459788 and dce49b60): early window 0-0.1 s, late window
0.1-0.5 s (the late stimulus kernel), baseline -0.5-0 s, 50 spikes,
alpha = 0.05, 10 trials. Spikes are counted on the model's stimulus-aligned
grid, so trials are exactly the model's included stimulus trials
(instruction trials are excluded unless the session was loaded with them).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from .dynamic_routing import STIMULUS_EVENTS, SessionData

DEFAULT_RESPONSE_WINDOWS: Mapping[str, tuple[float, float]] = {
    "early": (0.0, 0.1),
    "late": (0.1, 0.5),
}


@dataclass(frozen=True)
class GateConfig:
    """Parameters of the responsiveness gates (see module docstring)."""

    windows: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_RESPONSE_WINDOWS)
    )
    baseline: tuple[float, float] = (-0.5, 0.0)
    min_spikes: int = 50
    alpha: float = 0.05
    min_trials: int = 10
    stimuli: tuple[str, ...] = STIMULUS_EVENTS

    def __post_init__(self) -> None:
        if not self.windows:
            raise ValueError("at least one response window is required")
        for name, (start, stop) in {**self.windows, "baseline": self.baseline}.items():
            if not (np.isfinite(start) and np.isfinite(stop) and stop > start):
                raise ValueError(f"window {name!r} must satisfy start < stop")
        if self.baseline[1] > 0:
            raise ValueError("the baseline window must end at or before stimulus onset")
        if self.min_spikes < 0 or self.min_trials < 2:
            raise ValueError("min_spikes must be >= 0 and min_trials >= 2")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["windows"] = {k: list(v) for k, v in self.windows.items()}
        return out


DEFAULT_GATES = GateConfig()


@dataclass(frozen=True)
class OnsetRows:
    """Model-row index of each included stimulus onset and its stimulus."""

    rows: np.ndarray
    stimulus: np.ndarray
    stimuli: tuple[str, ...]
    dt: float
    relative_bin_starts: np.ndarray


def stimulus_onset_rows(
    session: SessionData, stimuli: Sequence[str] = STIMULUS_EVENTS
) -> OnsetRows:
    """Locate the model row that starts at each included stimulus onset."""
    rel = np.asarray(session.bin_starts, dtype=float) - session.task_start_time
    rows, stim = [], []
    for k, name in enumerate(stimuli):
        times = np.asarray(session.data.events.get(name, np.zeros(0)), dtype=float)
        idx = np.searchsorted(rel, times - 1e-6)
        ok = (idx < rel.size) & (
            np.abs(rel[np.minimum(idx, rel.size - 1)] - times) <= 1e-3
        )
        if not np.all(ok):
            raise ValueError(
                f"{np.count_nonzero(~ok)} {name!r} onsets do not start a model row; "
                "the grid must be stimulus-aligned"
            )
        rows.append(idx)
        stim.append(np.full(idx.size, k))
    rows_a = np.concatenate(rows) if rows else np.zeros(0, dtype=int)
    stim_a = np.concatenate(stim) if stim else np.zeros(0, dtype=int)
    order = np.argsort(rows_a, kind="stable")
    return OnsetRows(rows_a[order], stim_a[order], tuple(stimuli), session.dt, rel)


def _window_counts(y: np.ndarray, onsets: OnsetRows, window: tuple[float, float]):
    """Spike counts in [onset + start, onset + stop) and a per-trial validity mask.

    A trial is valid when every bin of the window exists and the bins are
    contiguous in time (no gap or overlap with a neighbouring trial's grid).
    """
    dt = onsets.dt
    lo = round(window[0] / dt)
    hi = round(window[1] / dt)
    if not (np.isclose(lo * dt, window[0]) and np.isclose(hi * dt, window[1])):
        raise ValueError(f"window {window} must be a multiple of dt = {dt}")
    offsets = np.arange(lo, hi)
    idx = onsets.rows[:, None] + offsets[None, :]
    n = y.size
    valid = (idx.min(axis=1) >= 0) & (idx.max(axis=1) < n)
    safe = np.clip(idx, 0, n - 1)
    rel = onsets.relative_bin_starts
    expected = rel[onsets.rows][:, None] + offsets[None, :] * dt
    valid &= np.all(np.abs(rel[safe] - expected) <= 1e-6, axis=1)
    return y[safe].sum(axis=1), valid


def _response_p(evoked: np.ndarray, stim: np.ndarray, n_stimuli: int, min_trials: int):
    per = np.full(n_stimuli, np.nan)
    for k in range(n_stimuli):
        x = evoked[stim == k]
        if x.size < min_trials:
            continue
        per[k] = stats.ttest_1samp(x, 0.0).pvalue if np.std(x) > 0 else 1.0
    tested = np.isfinite(per)
    p = float(min(1.0, n_stimuli * np.min(per[tested]))) if tested.any() else 1.0
    return p, per


def response_gates(
    y: np.ndarray,
    onsets: OnsetRows,
    config: GateConfig | None = None,
) -> dict[str, Any]:
    """Compute the responsiveness gates of one unit.

    ``y`` is the unit's binned target on the model grid (``load_unit_target``)
    and ``onsets`` comes from :func:`stimulus_onset_rows`. Returns, per
    response window, ``n_spikes``, ``n_trials``, ``response_p``, the
    per-stimulus uncorrected p-values and mean evoked rates (Hz), and the
    ``responsive`` and ``gate`` flags; plus ``n_spikes_baseline``.
    """
    cfg = GateConfig() if config is None else config
    y = np.asarray(y, dtype=float).ravel()
    n_stim = len(onsets.stimuli)
    pre, pre_ok = _window_counts(y, onsets, cfg.baseline)
    pre_rate = pre / (cfg.baseline[1] - cfg.baseline[0])
    out: dict[str, Any] = {"n_spikes_baseline": float(pre[pre_ok].sum())}
    for name, window in cfg.windows.items():
        counts, ok = _window_counts(y, onsets, window)
        ok &= pre_ok
        evoked = counts[ok] / (window[1] - window[0]) - pre_rate[ok]
        stim = onsets.stimulus[ok]
        p, per = _response_p(evoked, stim, n_stim, cfg.min_trials)
        n_spikes = float(counts[ok].sum())
        responsive = bool(p < cfg.alpha)
        out[name] = {
            "window": list(window),
            "n_trials": int(ok.sum()),
            "n_spikes": n_spikes,
            "response_p": p,
            "response_p_per_stimulus": {
                s: (None if not np.isfinite(v) else float(v))
                for s, v in zip(onsets.stimuli, per)
            },
            "evoked_hz_per_stimulus": {
                s: (float(evoked[stim == k].mean()) if np.any(stim == k) else None)
                for k, s in enumerate(onsets.stimuli)
            },
            "responsive": responsive,
            "gate": bool(responsive and n_spikes >= cfg.min_spikes),
        }
    return out


def session_response_gates(
    session: SessionData,
    targets: Mapping[str, np.ndarray],
    config: GateConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Gates for every unit of a session (``targets``: unit id -> binned target)."""
    cfg = GateConfig() if config is None else config
    onsets = stimulus_onset_rows(session, cfg.stimuli)
    return {unit: response_gates(y, onsets, cfg) for unit, y in targets.items()}
