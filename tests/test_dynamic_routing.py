import unittest
from unittest import mock

import numpy as np
import polars as pl

from gain_glm import ModelSpec, Signal
from gain_glm.dynamic_routing import (
    DEFAULT_DROPOUTS,
    DEFAULT_MODEL,
    LATE_STIMULUS_PREDICTOR_NAMES,
    NO_FACE_MODEL,
    NO_HIT_LONG_STIM_MODEL,
    ONLY_BASELINE_MODEL,
    STIMULUS_EVENTS,
    _context_block_index,
    load_session,
    load_unit_target,
    prepare,
    qc_unit_ids,
)


class UnitQCTests(unittest.TestCase):
    def setUp(self):
        passing = {
            "unit_id": "boundary",
            "is_qc_pass": False,
            "custom_qc": True,
            "decoder_label": "good",
            "amplitude_cutoff": 0.1,
            "isi_violations_ratio": 0.5,
            "presence_ratio": 0.7,
            "activity_drift": 0.2,
        }
        rows = [passing, dict(passing, unit_id="default", is_qc_pass=True)]
        for column, value in (
            ("amplitude_cutoff", 0.11),
            ("isi_violations_ratio", 0.51),
            ("presence_ratio", 0.69),
            ("activity_drift", 0.21),
            ("activity_drift", None),
            ("decoder_label", "noise"),
        ):
            rows.append(dict(passing, unit_id=str(len(rows)), **{column: value}))
        self.units = pl.DataFrame(rows)
        self.sql = (
            "amplitude_cutoff <= 0.1 AND isi_violations_ratio <= 0.5 "
            "AND presence_ratio >= 0.7 AND activity_drift <= 0.2"
        )

    def select(self, **kwargs):
        with mock.patch(
            "gain_glm.dynamic_routing.lazynwb.scan_nwb",
            return_value=self.units.lazy(),
        ) as scan:
            result = qc_unit_ids("fake.nwb", **kwargs)
        scan.assert_called_once_with("fake.nwb", "/units")
        return result

    def test_default_and_custom_boolean_columns(self):
        self.assertEqual(self.select(), ["default"])
        self.assertEqual(
            self.select(qc_column="custom_qc"),
            self.units.filter(pl.col("decoder_label") != "noise")["unit_id"].to_list(),
        )

    def test_combined_thresholds_replace_default_column(self):
        expression = (
            (pl.col("amplitude_cutoff") <= 0.1)
            & (pl.col("isi_violations_ratio") <= 0.5)
            & (pl.col("presence_ratio") >= 0.7)
            & (pl.col("activity_drift") <= 0.2)
        )
        # Custom criteria must also work on a table without the default column.
        self.units = self.units.drop("is_qc_pass")
        for predicate in (expression, self.sql):
            with self.subTest(predicate=str(predicate)):
                self.assertEqual(
                    self.select(qc_filter=predicate), ["boundary", "default"]
                )

    def test_filter_can_include_boolean_column_and_or_conditions(self):
        self.assertEqual(
            self.select(qc_filter=f"is_qc_pass AND ({self.sql})"), ["default"]
        )
        self.assertEqual(
            self.select(qc_filter="is_qc_pass OR unit_id = 'boundary'"),
            ["boundary", "default"],
        )

    def test_reads_are_anonymous_and_restore_global_setting(self):
        import lazynwb

        seen = []

        def scan(path, table):
            seen.append(lazynwb.config.anon)
            return self.units.lazy()

        previous = lazynwb.config.anon
        try:
            # dr-datacube sets this to None when it is imported
            lazynwb.config.anon = None
            with mock.patch(
                "gain_glm.dynamic_routing.lazynwb.scan_nwb", side_effect=scan
            ):
                qc_unit_ids("fake.nwb")
            self.assertEqual(seen, [True])
            self.assertIsNone(lazynwb.config.anon)
            with (
                mock.patch(
                    "gain_glm.dynamic_routing.lazynwb.scan_nwb",
                    side_effect=RuntimeError("read failed"),
                ),
                self.assertRaises(RuntimeError),
            ):
                qc_unit_ids("fake.nwb")
            self.assertIsNone(lazynwb.config.anon)
        finally:
            lazynwb.config.anon = previous

    def test_unit_metadata_selects_available_columns(self):
        from gain_glm.dynamic_routing import unit_metadata

        with mock.patch(
            "gain_glm.dynamic_routing.lazynwb.scan_nwb", return_value=self.units.lazy()
        ) as scan:
            meta = unit_metadata("fake.nwb", ("activity_drift", "structure", "snr"))
        scan.assert_called_once_with("fake.nwb", "/units", exclude_array_columns=True)
        self.assertEqual(meta.columns, ["unit_id", "activity_drift"])
        self.assertEqual(meta.height, self.units.height)

    def test_no_matches_and_missing_columns(self):
        self.assertEqual(self.select(qc_filter="amplitude_cutoff < 0"), [])
        with self.assertRaises(pl.exceptions.ColumnNotFoundError):
            self.select(qc_filter="missing_metric < 0.1")


class DynamicRoutingAdapterTests(unittest.TestCase):
    def load_fake_session(
        self,
        *models,
        instruction=None,
        stimulus_times=None,
        use_instruction_trials=False,
    ):
        instruction = [False, False] if instruction is None else instruction
        stimulus_times = [10.2, 11.2] if stimulus_times is None else stimulus_times
        trial_rows = {
            "start_time": [10.0, 11.0],
            "stop_time": [11.0, 12.0],
            "stim_start_time": stimulus_times,
            "is_instruction": instruction,
            "is_vis_rewarded": [False, True],
            "is_aud_target": [True, False],
            "is_aud_nontarget": [False, False],
            "is_vis_target": [False, True],
            "is_vis_nontarget": [False, False],
            "is_hit": [True, True],
            "is_miss": [False, False],
            "is_correct_reject": [False, False],
            "is_false_alarm": [False, False],
        }
        sample_times = np.linspace(10, 12, 41)
        pose_columns = {}
        for feature in ("ear_base_l", "jaw", "nose_tip", "whisker_pad_l_side"):
            pose_columns[feature + "_x"] = np.linspace(0, 1, sample_times.size)
            pose_columns[feature + "_y"] = np.linspace(1, 0, sample_times.size)
            pose_columns[feature + "_likelihood"] = np.ones(sample_times.size)
            pose_columns[feature + "_temporal_norm"] = np.zeros(sample_times.size)
        pupil_values = np.cos(sample_times)
        pupil_values[5] = 999
        pupil_bad_frames = np.zeros(sample_times.size, dtype=bool)
        pupil_bad_frames[5] = True
        tables = {
            "/processing/behavior/licks": pl.DataFrame({"timestamps": [10.4, 11.4]}),
            "/processing/behavior/rewards": pl.DataFrame({"timestamps": [10.5, 11.5]}),
            "/processing/behavior/running_speed": pl.DataFrame(
                {"timestamps": sample_times, "data": np.sin(sample_times)}
            ),
            "/processing/behavior/eye_tracking": pl.DataFrame(
                {
                    "timestamps": sample_times,
                    "pupil_area": pupil_values,
                    "pupil_is_bad_frame": pupil_bad_frames,
                }
            ),
            "/processing/behavior/lp_side_camera": pl.DataFrame(pose_columns),
            "/acquisition/frametimes_side_camera": pl.DataFrame(
                {"timestamps": sample_times}
            ),
        }
        scanned_paths = []

        def read_nwb(nwb_path, path):
            self.assertEqual(nwb_path, "fake.nwb")
            self.assertEqual(path, "/intervals/trials")
            return pl.DataFrame(trial_rows)

        def scan_nwb(nwb_path, path):
            self.assertEqual(nwb_path, "fake.nwb")
            scanned_paths.append(path)
            return tables[path].lazy()

        with (
            mock.patch(
                "gain_glm.dynamic_routing.lazynwb.read_nwb",
                side_effect=read_nwb,
            ),
            mock.patch(
                "gain_glm.dynamic_routing.lazynwb.scan_nwb",
                side_effect=scan_nwb,
            ),
        ):
            session = load_session(
                "fake.nwb",
                *models,
                use_instruction_trials=use_instruction_trials,
            )
        return session, scanned_paths

    def make_session(self):
        session, _ = self.load_fake_session(DEFAULT_MODEL)
        return session

    def test_named_inputs_are_task_relative(self):
        data = self.make_session().data
        np.testing.assert_allclose(data.events["is_aud_target"], [0.2])
        np.testing.assert_allclose(data.events["is_vis_target"], [1.2])
        np.testing.assert_array_equal(data.trial_index[:40], 0)
        np.testing.assert_array_equal(data.trial_index[40:], 1)
        np.testing.assert_array_equal(data.trial_values["trial_context"], [-1, 1])
        np.testing.assert_array_equal(data.cv_groups, [0, 1])
        self.assertNotIn("is_miss", data.events)
        context_baseline = data.signals["context_baseline"]
        self.assertIsNone(context_baseline.times)
        np.testing.assert_array_equal(context_baseline.values[:40], -1)
        np.testing.assert_array_equal(context_baseline.values[40:], 1)
        self.assertNotIn(999, data.signals["pupil_area"].values)

    def test_context_blocks_are_contiguous_context_runs(self):
        np.testing.assert_array_equal(
            _context_block_index([-1, -1, 1, 1, -1, -1, 1]),
            [0, 0, 1, 1, 2, 2, 3],
        )

    def test_bins_and_stimulus_kernels_are_aligned_to_each_onset(self):
        stimulus_times = np.array([10.212, 11.219])
        session, _ = self.load_fake_session(
            DEFAULT_MODEL,
            stimulus_times=stimulus_times,
        )
        prepared = prepare(session, DEFAULT_MODEL)

        for trial, stimulus_time in enumerate(stimulus_times):
            rows = np.flatnonzero(session.data.trial_index == trial)
            relative_edges = (session.bin_starts[rows] - stimulus_time) / session.dt
            np.testing.assert_allclose(relative_edges, np.rint(relative_edges))
            anchor_row = rows[np.flatnonzero(np.isclose(relative_edges, 0))[0]]
            source = "is_aud_target" if trial == 0 else "is_vis_target"
            active_rows = np.flatnonzero(prepared.base_blocks[source].any(axis=1))
            np.testing.assert_array_equal(
                active_rows,
                np.arange(anchor_row, anchor_row + 4),
            )

            trial_start = 10.0 + trial
            trial_end = 11.0 + trial
            self.assertGreaterEqual(session.bin_starts[rows[0]], trial_start)
            self.assertLess(session.bin_starts[rows[0]] - trial_start, session.dt)
            self.assertLessEqual(
                session.bin_starts[rows[-1]] + session.dt,
                trial_end + 1e-9,
            )
            self.assertLess(
                trial_end - (session.bin_starts[rows[-1]] + session.dt),
                session.dt,
            )

    def test_dynamic_convolutions_do_not_cross_trial_boundaries(self):
        model = ModelSpec(
            (
                Signal(
                    "past",
                    source="context_baseline",
                    window=(0, 0.05),
                    n_basis=2,
                    basis="identity",
                ),
                Signal(
                    "future",
                    source="context_baseline",
                    window=(-0.025, 0.025),
                    n_basis=2,
                    basis="identity",
                ),
            ),
            name="boundary_test",
            dt=DEFAULT_MODEL.dt,
        )
        session, _ = self.load_fake_session(
            model,
            stimulus_times=[10.212, 11.219],
        )
        prepared = prepare(session, model)
        first_second_trial = np.flatnonzero(session.data.trial_index == 1)[0]
        last_first_trial = np.flatnonzero(session.data.trial_index == 0)[-1]

        np.testing.assert_array_equal(
            prepared.base_blocks["past"][first_second_trial],
            [1, 0],
        )
        np.testing.assert_array_equal(
            prepared.base_blocks["future"][last_first_trial],
            [0, -1],
        )

    def test_continuous_signals_are_sampled_at_aligned_bin_centers(self):
        model = ModelSpec(
            (Signal("running_speed", window=(0, 0), n_basis=1),),
            name="aligned_running",
            dt=DEFAULT_MODEL.dt,
        )
        session, _ = self.load_fake_session(
            model,
            stimulus_times=[10.212, 11.219],
        )
        prepared = prepare(session, model)
        sample_times = np.linspace(10, 12, 41)
        expected = np.interp(
            session.bin_starts + session.dt / 2,
            sample_times,
            np.sin(sample_times),
        )
        np.testing.assert_allclose(
            prepared.base_blocks["running_speed"][:, 0], expected
        )

    def test_unit_spikes_use_the_stimulus_aligned_bins(self):
        session, _ = self.load_fake_session(
            DEFAULT_MODEL,
            stimulus_times=[10.212, 11.219],
        )
        units = pl.DataFrame(
            {
                "unit_id": ["unit"],
                "spike_times": [[10.005, 10.211, 10.212, 10.236, 10.237]],
            }
        )
        with mock.patch(
            "gain_glm.dynamic_routing.lazynwb.scan_nwb",
            return_value=units.lazy(),
        ):
            target = load_unit_target(session, "unit")

        first_trial_rows = np.flatnonzero(session.data.trial_index == 0)
        anchor_row = first_trial_rows[
            np.flatnonzero(np.isclose(session.bin_starts[first_trial_rows], 10.212))[0]
        ]
        self.assertEqual(target.sum(), 4)
        np.testing.assert_array_equal(
            target[anchor_row - 1 : anchor_row + 2],
            [1, 2, 1],
        )

    def test_instruction_trials_are_excluded_by_default(self):
        session, _ = self.load_fake_session(
            DEFAULT_MODEL,
            instruction=[False, True],
        )

        self.assertEqual(session.included_trial_mask.tolist(), [True, False])
        np.testing.assert_allclose(session.data.events["is_aud_target"], [0.2])
        self.assertEqual(session.data.events["is_vis_target"].size, 0)

        prepared = prepare(session, DEFAULT_MODEL)
        self.assertTrue(prepared.fit_mask[:40].any())
        self.assertFalse(prepared.fit_mask[40:].any())

    def test_instruction_trials_can_be_included(self):
        session, _ = self.load_fake_session(
            DEFAULT_MODEL,
            instruction=[False, True],
            use_instruction_trials=True,
        )
        self.assertEqual(session.included_trial_mask.tolist(), [True, True])
        np.testing.assert_allclose(session.data.events["is_vis_target"], [1.2])
        self.assertTrue(prepare(session, DEFAULT_MODEL).fit_mask[40:].any())

    def test_no_face_model_does_not_load_or_process_pose(self):
        session, scanned_paths = self.load_fake_session(NO_FACE_MODEL)
        self.assertNotIn("/processing/behavior/lp_side_camera", scanned_paths)
        self.assertNotIn("/acquisition/frametimes_side_camera", scanned_paths)
        self.assertTrue(
            {"ear", "jaw", "nose", "whisker_pad"}.isdisjoint(session.data.signals)
        )

    def test_loader_reads_only_sources_required_by_model(self):
        running_model = ModelSpec(
            (Signal("running_speed", window=(0, 0), n_basis=1),),
            name="running_only",
            dt=DEFAULT_MODEL.dt,
        )
        session, scanned_paths = self.load_fake_session(running_model)
        self.assertEqual(
            scanned_paths,
            ["/processing/behavior/running_speed"],
        )
        self.assertEqual(set(session.data.signals), {"running_speed"})
        self.assertEqual(session.data.events, {})
        self.assertEqual(session.data.trial_values, {})

    def test_loader_uses_union_of_multiple_models(self):
        running_model = ModelSpec(
            (Signal("running_speed", window=(0, 0), n_basis=1),),
            name="running_only",
            dt=DEFAULT_MODEL.dt,
        )
        pupil_model = ModelSpec(
            (Signal("pupil_area", window=(0, 0), n_basis=1),),
            name="pupil_only",
            dt=DEFAULT_MODEL.dt,
        )
        session, scanned_paths = self.load_fake_session(running_model, pupil_model)
        self.assertEqual(
            scanned_paths,
            [
                "/processing/behavior/running_speed",
                "/processing/behavior/eye_tracking",
            ],
        )
        self.assertEqual(set(session.data.signals), {"running_speed", "pupil_area"})

    def test_loader_rejects_unsupported_sources_before_nwb_access(self):
        model = ModelSpec(
            (Signal("unknown", window=(0, 0), n_basis=1),),
            name="unknown",
            dt=DEFAULT_MODEL.dt,
        )
        with (
            mock.patch("gain_glm.dynamic_routing.lazynwb.read_nwb") as read_nwb,
            self.assertRaisesRegex(ValueError, "unsupported.*unknown"),
        ):
            load_session("fake.nwb", model)
        read_nwb.assert_not_called()

    def test_default_model_prepares_without_builder_functions(self):
        prepared = prepare(self.make_session(), DEFAULT_MODEL)
        self.assertEqual(set(prepared.base_blocks), set(DEFAULT_MODEL.predictor_names))
        self.assertEqual(prepared.base_blocks["rewards"].shape, (80, 4))
        for source, name in zip(STIMULUS_EVENTS, LATE_STIMULUS_PREDICTOR_NAMES):
            predictor = DEFAULT_MODEL.predictor(name)
            self.assertEqual(predictor.source, source)
            self.assertEqual(predictor.window, (0.1, 0.5))
            self.assertEqual(predictor.n_basis, 4)
            self.assertEqual(predictor.gains, ("context",))
            self.assertEqual(prepared.base_blocks[name].shape, (80, 4))
        self.assertEqual(DEFAULT_MODEL.fit_window, (-1.0, 1.0))
        self.assertEqual(DEFAULT_MODEL.fit_events, STIMULUS_EVENTS)
        self.assertEqual(DEFAULT_MODEL.dropouts, DEFAULT_DROPOUTS)
        self.assertTrue(prepared.fit_mask.all())

        resolved = {
            dropout.name: dropout.resolve(prepared) for dropout in DEFAULT_DROPOUTS
        }
        self.assertEqual(
            resolved["early_stim_context_gain"].gain_terms,
            tuple(("context", name) for name in STIMULUS_EVENTS),
        )
        self.assertEqual(
            resolved["late_stim_context_gain"].gain_terms,
            tuple(("context", name) for name in LATE_STIMULUS_PREDICTOR_NAMES),
        )

        self.assertEqual(
            tuple(dropout.name for dropout in NO_HIT_LONG_STIM_MODEL.dropouts),
            ("context", "context_baseline"),
        )
        self.assertEqual(
            tuple(dropout.name for dropout in ONLY_BASELINE_MODEL.dropouts),
            ("context_baseline",),
        )
        for name in ("ear", "jaw", "nose", "whisker_pad"):
            self.assertEqual(
                ONLY_BASELINE_MODEL.predictor(name).orthogonalize_against,
                "context_baseline",
            )


if __name__ == "__main__":
    unittest.main()
