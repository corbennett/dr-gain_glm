import contextlib
import types
import unittest
from unittest import mock

from gain_glm.sessions import select_sessions

CATALOG = {
    # session_type: (behavior-pass ids, all ids)
    "brainwide": (["a_1", "a_2"], ["a_0", "a_1", "a_2"]),
    "naive": (["n_1"], ["n_1", "n_2"]),
}


def fake_datacube(nwb_ids, default_version="v0.0.305"):
    overrides = []

    class Config:
        version = default_version

        @contextlib.contextmanager
        def override(self, **kwargs):
            overrides.append(kwargs)
            yield

    def get_session_ids_from_github(kind, with_behavior_filter=True):
        passing, everything = CATALOG[kind]
        return list(passing if with_behavior_filter else everything)

    def list_nwb_sources():
        version = overrides[-1]["version"]
        return tuple(f"s3://cache/nwb/{version}/{s}.nwb" for s in nwb_ids)

    module = types.ModuleType("dr_datacube")
    module.config = Config()
    module.get_session_ids_from_github = get_session_ids_from_github
    module.list_nwb_sources = list_nwb_sources
    return module, overrides


class SelectSessionsTests(unittest.TestCase):
    def select(self, nwb_ids, **kwargs):
        module, overrides = fake_datacube(nwb_ids)
        with mock.patch.dict("sys.modules", {"dr_datacube": module}):
            return select_sessions(**kwargs), overrides

    def test_behavior_pass_sessions_with_nwb(self):
        table, overrides = self.select(["a_0", "a_1", "a_2", "n_1"])
        self.assertEqual(table["session_id"].to_list(), ["a_1", "a_2"])
        self.assertTrue(table["is_behavior_pass"].all())
        self.assertEqual(table["nwb_path"][0], "s3://cache/nwb/v0.0.305/a_1.nwb")
        self.assertEqual(table["datacube_version"].unique().to_list(), ["v0.0.305"])
        # NWB files are always listed from the public cache, anonymously
        self.assertEqual(
            overrides, [{"version": "v0.0.305", "use_cache": True, "anon": True}]
        )

    def test_all_sessions_keep_flag_and_drop_missing_nwb(self):
        with self.assertLogs("gain_glm.sessions", level="WARNING") as logs:
            table, _ = self.select(
                ["n_1", "a_1"], session_type="naive", behavior_pass_only=False
            )
        self.assertEqual(table["session_id"].to_list(), ["n_1"])
        self.assertEqual(table["is_behavior_pass"].to_list(), [True])
        self.assertIn("n_2", logs.output[0])

    def test_several_types_and_other_version(self):
        table, overrides = self.select(
            ["a_1", "a_2", "n_1"],
            session_type=["brainwide", "naive"],
            datacube_version="v0.0.301",
        )
        self.assertEqual(
            table["session_type"].to_list(), ["brainwide", "brainwide", "naive"]
        )
        self.assertEqual(overrides[-1]["version"], "v0.0.301")
        self.assertTrue(table["nwb_path"].str.contains("v0.0.301").all())

    def test_unknown_session_type(self):
        with self.assertRaisesRegex(ValueError, "unknown session_type"):
            self.select([], session_type="expert")


if __name__ == "__main__":
    unittest.main()
