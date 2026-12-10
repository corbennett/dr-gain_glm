import unittest

import numpy as np
from scipy import stats

from gain_glm.responsiveness import (
    GateConfig,
    OnsetRows,
    response_gates,
    session_response_gates,
    stimulus_onset_rows,
)

DT = 0.025
STIMULI = ("is_aud_target", "is_aud_nontarget", "is_vis_target", "is_vis_nontarget")


def make_grid(n_trials=200, trial_bins=80, onset_bin=40, seed=0):
    """Contiguous stimulus-aligned grid: one onset per trial, stimuli cycling."""
    rel = np.arange(n_trials * trial_bins) * DT
    rows = np.arange(n_trials) * trial_bins + onset_bin
    stim = np.arange(n_trials) % 4
    return OnsetRows(rows, stim, STIMULI, DT, rel)


def poisson_target(onsets, rate_hz, rng, bumps=()):
    """Background Poisson spikes plus (window_bins, extra_rate_hz, stimuli) bumps."""
    lam = np.full(onsets.relative_bin_starts.size, rate_hz * DT)
    for (lo, hi), extra, stim in bumps:
        for row, s in zip(onsets.rows, onsets.stimulus):
            if s in stim:
                lam[row + lo : row + hi] += extra * DT
    return rng.poisson(np.clip(lam, 0, None)).astype(float)


def reference_early_p(y, onsets):
    """Run a5459788 02_run_session.model_free (early responsiveness), verbatim logic."""
    early = np.stack([y[onsets.rows + j] for j in range(4)]).sum(0)
    pre = np.stack([y[onsets.rows - j] for j in range(1, 21)]).sum(0)
    ev = early / 0.1 - pre / 0.5
    presp = 1.0
    for k in range(4):
        m = onsets.stimulus == k
        if m.sum() >= 10:
            presp = min(
                presp,
                4 * stats.ttest_1samp(ev[m], 0).pvalue if ev[m].std() > 0 else 4.0,
            )
    return (
        min(presp, 1.0),
        early.sum(),
        bool(early.sum() >= 50 and min(presp, 1.0) < 0.05),
    )


class ResponseGateTests(unittest.TestCase):
    def test_early_responder_passes_early_gate_only(self):
        rng = np.random.default_rng(1)
        onsets = make_grid()
        y = poisson_target(onsets, 5, rng, bumps=[((0, 4), 60, {2, 3})])
        g = response_gates(y, onsets)
        self.assertTrue(g["early"]["gate"])
        self.assertLess(g["early"]["response_p"], 1e-6)
        self.assertGreater(g["early"]["evoked_hz_per_stimulus"]["is_vis_target"], 30)
        self.assertFalse(g["late"]["responsive"])

    def test_suppression_counts_as_response(self):
        rng = np.random.default_rng(2)
        onsets = make_grid()
        y = poisson_target(onsets, 40, rng, bumps=[((4, 20), -35, {0, 1, 2, 3})])
        g = response_gates(y, onsets)
        self.assertTrue(g["late"]["gate"])
        self.assertLess(g["late"]["evoked_hz_per_stimulus"]["is_aud_target"], -20)

    def test_spike_budget_blocks_sparse_responders(self):
        onsets = make_grid()
        y = np.zeros(onsets.relative_bin_starts.size)
        # 30 early spikes, each in a different trial of one stimulus, no baseline spikes
        y[onsets.rows[onsets.stimulus == 0][:30]] = 1.0
        g = response_gates(y, onsets)
        self.assertEqual(g["early"]["n_spikes"], 30)
        self.assertTrue(g["early"]["responsive"])
        self.assertFalse(g["early"]["gate"])

    def test_silent_unit_is_not_responsive(self):
        onsets = make_grid()
        g = response_gates(np.zeros(onsets.relative_bin_starts.size), onsets)
        for w in ("early", "late"):
            self.assertEqual(g[w]["response_p"], 1.0)
            self.assertFalse(g[w]["gate"])

    def test_null_is_conservative(self):
        onsets = make_grid()
        rng = np.random.default_rng(3)
        passed = [
            response_gates(poisson_target(onsets, 8, rng), onsets)["early"][
                "responsive"
            ]
            for _ in range(400)
        ]
        self.assertLess(np.mean(passed), 0.08)

    def test_bonferroni_over_stimuli_and_min_trials(self):
        rng = np.random.default_rng(4)
        onsets = make_grid()
        y = poisson_target(onsets, 5, rng, bumps=[((0, 4), 40, {1})])
        g = response_gates(y, onsets)["early"]
        per = np.array([v for v in g["response_p_per_stimulus"].values()])
        self.assertAlmostEqual(g["response_p"], min(1.0, 4 * per.min()))
        # with too few trials per stimulus nothing is tested
        g2 = response_gates(y, onsets, GateConfig(min_trials=1000))["early"]
        self.assertEqual(g2["response_p"], 1.0)
        self.assertTrue(all(v is None for v in g2["response_p_per_stimulus"].values()))

    def test_trials_with_incomplete_or_noncontiguous_windows_are_dropped(self):
        onsets = make_grid(n_trials=40)
        rel = onsets.relative_bin_starts.copy()
        rel[onsets.rows[3] - 5 :] += 1.0  # time gap inside trial 3's baseline window
        shifted = OnsetRows(onsets.rows, onsets.stimulus, STIMULI, DT, rel)
        g = response_gates(np.zeros(rel.size), shifted)
        self.assertEqual(g["early"]["n_trials"], 39)
        edge = OnsetRows(
            np.array([5, 100]), np.array([0, 1]), STIMULI, DT, np.arange(200) * DT
        )
        self.assertEqual(response_gates(np.zeros(200), edge)["early"]["n_trials"], 1)

    def test_matches_reference_implementation(self):
        """Same numbers as the gate used in Code Ocean runs a5459788 / dce49b60."""
        onsets = make_grid(n_trials=240)
        rng = np.random.default_rng(5)
        for i in range(60):
            rate = rng.uniform(0.2, 20)
            extra = rng.choice([0, 0, 10, 30, -0.8 * rate])
            y = poisson_target(onsets, rate, rng, bumps=[((0, 4), extra, {i % 4})])
            p_ref, spk_ref, gate_ref = reference_early_p(y, onsets)
            g = response_gates(y, onsets)["early"]
            self.assertAlmostEqual(g["response_p"], p_ref, places=12)
            self.assertEqual(g["n_spikes"], spk_ref)
            self.assertEqual(g["gate"], gate_ref)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            GateConfig(baseline=(-0.5, 0.1))
        with self.assertRaises(ValueError):
            GateConfig(windows={"bad": (0.1, 0.0)})
        with self.assertRaises(ValueError):
            GateConfig(alpha=1.5)
        with self.assertRaises(ValueError):
            response_gates(
                np.zeros(100),
                make_grid(n_trials=1),
                GateConfig(windows={"odd": (0.0, 0.03)}),
            )


class SessionOnsetTests(unittest.TestCase):
    def test_onset_rows_on_dynamic_routing_session(self):
        from test_dynamic_routing import DynamicRoutingAdapterTests

        from gain_glm.dynamic_routing import DEFAULT_MODEL

        helper = DynamicRoutingAdapterTests("test_named_inputs_are_task_relative")
        session, _ = helper.load_fake_session(DEFAULT_MODEL)
        onsets = stimulus_onset_rows(session)
        rel = session.bin_starts - session.task_start_time
        np.testing.assert_allclose(rel[onsets.rows], [0.2, 1.2])
        self.assertEqual(
            [onsets.stimuli[k] for k in onsets.stimulus],
            ["is_aud_target", "is_vis_target"],
        )
        y = np.zeros(session.n_time)
        y[onsets.rows] = 1
        # onsets are 0.2 s after trial start, so use a 0.2 s baseline
        cfg = GateConfig(baseline=(-0.2, 0.0), min_trials=2)
        gates = session_response_gates(session, {"u": y}, cfg)
        self.assertEqual(gates["u"]["early"]["n_spikes"], 2)
        self.assertEqual(gates["u"]["early"]["n_trials"], 2)
        # default 0.5 s baseline: trial 0's would start before the grid (dropped); trial 1's
        # runs into trial 0's bins, which are contiguous in time (kept, as in run a5459788)
        self.assertEqual(
            session_response_gates(session, {"u": y})["u"]["early"]["n_trials"], 1
        )


if __name__ == "__main__":
    unittest.main()
