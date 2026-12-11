import subprocess
import unittest
from datetime import UTC, datetime
from unittest import mock

from gain_glm import provenance


class ProvenanceTests(unittest.TestCase):
    def test_infer_datacube_version(self):
        infer = provenance.infer_datacube_version
        self.assertEqual(infer("s3://b/cache/nwb/v0.0.305/s.nwb"), "v0.0.305")
        self.assertEqual(
            infer("/data/dynamicrouting_datacube_v0.0.301/nwb/s.nwb"), None
        )
        self.assertIsNone(infer("session.nwb"))

    def test_session_provenance_fields(self):
        started = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        with mock.patch.dict("os.environ", {"SLURM_JOB_ID": "42"}):
            prov = provenance.session_provenance("x/v1.2.3/s.nwb", started_at=started)
        self.assertEqual(prov["datacube_version"], "v1.2.3")
        self.assertEqual(prov["started_at_utc"], "2026-01-02T03:04:05+00:00")
        self.assertEqual(prov["slurm_job_id"], "42")
        for key in ("gain_glm_version", "gain_glm", "python", "packages"):
            self.assertIn(key, prov)
        self.assertIsNotNone(prov["packages"]["numpy"])

    def test_code_revision_without_git(self):
        with (
            mock.patch(
                "gain_glm.provenance.importlib.metadata.distribution",
                return_value=mock.Mock(read_text=mock.Mock(return_value=None)),
            ),
            mock.patch(
                "gain_glm.provenance.subprocess.run",
                side_effect=subprocess.CalledProcessError(128, "git"),
            ),
        ):
            self.assertEqual(provenance.code_revision()["commit"], None)

    def test_code_revision_from_vcs_install(self):
        record = '{"url": "https://github.com/x/y", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}'
        with mock.patch(
            "gain_glm.provenance.importlib.metadata.distribution",
            return_value=mock.Mock(read_text=mock.Mock(return_value=record)),
        ):
            rev = provenance.code_revision()
        self.assertEqual(
            rev, {"commit": "abc123", "dirty": None, "source": "https://github.com/x/y"}
        )


if __name__ == "__main__":
    unittest.main()
