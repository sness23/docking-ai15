"""Stage 2 — download structure files and per-entry metadata.

Structure coordinates come from RCSB as PDB files (biotite). Resolution is
read from the RCSB Data API REST endpoint and is used later to pick the
alignment reference (the highest-resolution structure).
"""

import logging
import os

from .config import Config
from .workspace import Workspace, http_get_json

log = logging.getLogger("pharmaco.fetch")

_ENTRY_API = "https://data.rcsb.org/rest/v1/core/entry/{}"


def _entry_resolution(pdb_id):
    """Return the reported resolution (Å) for ``pdb_id``, or ``None``."""
    data = http_get_json(_ENTRY_API.format(pdb_id))
    if not data:
        return None
    info = data.get("rcsb_entry_info", {})
    res = info.get("resolution_combined")
    if isinstance(res, list) and res:
        return float(res[0])
    if isinstance(res, (int, float)):
        return float(res)
    return None


def _download(pdb_id, dest_dir, fmt):
    """Download one structure; return its path or ``None`` on failure."""
    from biotite.database.rcsb import fetch

    try:
        path = fetch(pdb_id, fmt, dest_dir, overwrite=False)
        # biotite may return a list when given a list; normalise.
        return path if isinstance(path, str) else path[0]
    except Exception as exc:  # network / unavailable format
        log.warning("Could not fetch %s as %s: %s", pdb_id, fmt, exc)
        return None


def run(ws: Workspace, cfg: Config):
    """Download every candidate structure and record metadata."""
    pdb_ids = ws.require("query")["pdb_ids"]
    structures = {}

    for pdb_id in pdb_ids:
        path = _download(pdb_id, ws.structures_dir, cfg.fetch.format)
        if path is None or not os.path.exists(path):
            continue
        resolution = _entry_resolution(pdb_id)
        structures[pdb_id] = {
            "path": os.path.relpath(path, ws.path),
            "resolution": resolution,
        }
        log.info(
            "fetched %s (%.2f Å)",
            pdb_id,
            resolution if resolution is not None else float("nan"),
        )

    if not structures:
        raise RuntimeError("No structures could be downloaded.")

    result = {"structures": structures, "n_fetched": len(structures)}
    ws.set("fetch", result)
    log.info("fetch: %d/%d structure(s) downloaded.", len(structures), len(pdb_ids))
    return result
