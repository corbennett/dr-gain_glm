"""Select Dynamic Routing sessions and their NWB files with dr-datacube.

``select_sessions`` joins the published datacube session catalog
(``dr_datacube.get_session_ids_from_github``) with the NWB files available in
the datacube's public scratch cache for one datacube version. It returns one
row per session with the session set (``brainwide``, ``naive`` or
``templeton``) and the set's behavior-pass flag:

* brainwide: >= 2 blocks of each rewarded modality with cross-modal d' >= 1
  and >= 10 contingent rewards;
* naive (context-naive): >= 4 blocks with >= 10 contingent rewards;
* templeton: >= 1 block with visual or auditory d' >= 1.

These criteria are defined in ``dr_datacube.behavior``. The published catalog
is generated for dr-datacube's default datacube version; selecting another
version with ``datacube_version`` only changes where NWB files are looked up.
"""

from __future__ import annotations

import logging
from collections.abc import Collection

import polars as pl

logger = logging.getLogger(__name__)

SESSION_TYPES = ("brainwide", "naive", "templeton")


def datacube_default_version() -> str:
    import dr_datacube as dc

    return dc.config.version


def select_sessions(
    session_type: str | Collection[str] = "brainwide",
    *,
    behavior_pass_only: bool = True,
    datacube_version: str | None = None,
) -> pl.DataFrame:
    """Return ``session_id, session_type, is_behavior_pass, nwb_path``.

    Sessions in the catalog without an NWB file in the cache are dropped with a
    warning. ``behavior_pass_only=False`` keeps every session of the requested
    set(s) and reports the behavior-pass flag.
    """
    import dr_datacube as dc

    types = [session_type] if isinstance(session_type, str) else list(session_type)
    unknown = sorted(set(types) - set(SESSION_TYPES))
    if unknown:
        raise ValueError(f"unknown session_type {unknown}; choose from {SESSION_TYPES}")
    version = dc.config.version if datacube_version is None else datacube_version
    catalog = []
    for kind in types:
        passing = set(dc.get_session_ids_from_github(kind, with_behavior_filter=True))
        everything = dc.get_session_ids_from_github(kind, with_behavior_filter=False)
        catalog += [
            {"session_id": s, "session_type": kind, "is_behavior_pass": s in passing}
            for s in everything
        ]
    table = pl.DataFrame(
        catalog,
        schema={
            "session_id": pl.String,
            "session_type": pl.String,
            "is_behavior_pass": pl.Boolean,
        },
    )
    if behavior_pass_only:
        table = table.filter(pl.col("is_behavior_pass"))
    with dc.config.override(version=version, use_cache=True, anon=True):
        sources = dc.list_nwb_sources()
    paths = pl.DataFrame(
        {"nwb_path": list(sources)}, schema={"nwb_path": pl.String}
    ).with_columns(
        session_id=pl.col("nwb_path")
        .str.split("/")
        .list.last()
        .str.split(".")
        .list.first()
    )
    joined = table.join(paths, on="session_id", how="left")
    missing = joined.filter(pl.col("nwb_path").is_null())["session_id"].to_list()
    if missing:
        logger.warning(
            "%d catalog sessions have no NWB file in the %s cache: %s",
            len(missing),
            version,
            ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""),
        )
    return (
        joined.filter(pl.col("nwb_path").is_not_null())
        .with_columns(datacube_version=pl.lit(version))
        .sort("session_id")
    )
