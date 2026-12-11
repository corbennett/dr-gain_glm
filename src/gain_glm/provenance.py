"""Provenance recorded with every session fit.

``environment()`` describes the code that ran: the gain-glm version and git
commit (and whether the working tree had uncommitted changes), Python, and the
versions of the numerical and data-access packages. ``session_provenance()``
adds the NWB file, the datacube version and the start time of one fit.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "polars",
    "joblib",
    "lazynwb",
    "dr-datacube",
    "hdmf-zarr",
    "zarr",
    "h5py",
)
_DATACUBE_VERSION = re.compile(r"(?:^|/)(v\d+\.\d+\.\d+)(?:/|$)")


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(directory: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def code_revision() -> dict[str, Any]:
    """The gain-glm commit: from a VCS install record, else from the source checkout."""
    try:
        direct = importlib.metadata.distribution("gain-glm").read_text(
            "direct_url.json"
        )
    except importlib.metadata.PackageNotFoundError:
        direct = None
    if direct:
        info = json.loads(direct)
        commit = info.get("vcs_info", {}).get("commit_id")
        if commit:
            return {"commit": commit, "dirty": None, "source": info.get("url")}
    source = Path(__file__).resolve().parent
    commit = _git(source, "rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None, "source": str(source)}
    status = _git(source, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "dirty": None if status is None else bool(status),
        "source": str(source),
    }


@functools.lru_cache(maxsize=1)
def environment() -> dict[str, Any]:
    """Code and package versions of this process (cached)."""
    return {
        "gain_glm_version": _version("gain-glm"),
        "gain_glm": code_revision(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in PACKAGES},
    }


def infer_datacube_version(nwb_path: str) -> str | None:
    """Datacube version from a path such as ``.../nwb/v0.0.305/<session>.nwb``."""
    match = _DATACUBE_VERSION.search(str(nwb_path))
    return match.group(1) if match else None


def session_provenance(
    nwb_path: str,
    *,
    datacube_version: str | None = None,
    started_at: datetime | None = None,
) -> dict[str, Any]:
    """Provenance of one session fit."""
    if datacube_version is not None:
        version, version_source = datacube_version, "argument"
    else:
        version = infer_datacube_version(nwb_path)
        version_source = None if version is None else "nwb_path"
    started = datetime.now(UTC) if started_at is None else started_at
    return {
        "nwb_path": str(nwb_path),
        "datacube_version": version,
        "datacube_version_source": version_source,
        "started_at_utc": started.astimezone(UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        **environment(),
    }
