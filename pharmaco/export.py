"""Stage 8 — write the consensus pharmacophore in several formats.

Four artifacts are produced:
  * ``pharmacophore.json``        — plain, inspectable feature list
  * ``pharmacophore.pml``         — LigandScout-style pharmacophore XML
  * ``pharmacophore_pharm3d.pkl`` — pickled RDKit ``Pharmacophore`` object
  * ``view_pharmacophore.pml``    — PyMOL script of labelled pseudoatoms
"""

import json
import logging
import os
import pickle

from .config import Config
from .data import FAMILY_CODE, FAMILY_COLOR
from .workspace import Workspace

log = logging.getLogger("pharmaco.export")


def _write_json(features, meta, path):
    payload = {"meta": meta, "features": features}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def _write_ligandscout(features, name, path):
    """Write a LigandScout-style pharmacophore XML.

    Directional features (donors/acceptors) are emitted as plain points:
    a ligand-ensemble consensus has no single bond vector, so only the
    interaction-point position is retained.
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<pharmacophore name="{name}" pharmacophoreType="LIGAND_SCOUT">',
    ]
    for i, f in enumerate(features):
        code = FAMILY_CODE.get(f["family"], "H")
        lines.append(
            f'  <point name="{code}" featureId="{code.lower()}_{i}" '
            f'optional="false" disabled="false" weight="1.000" id="feature{i}">'
        )
        lines.append(
            f'    <position x3="{f["x"]:.4f}" y3="{f["y"]:.4f}" '
            f'z3="{f["z"]:.4f}" tolerance="{f["radius"]:.4f}"/>'
        )
        lines.append("  </point>")
    lines.append("</pharmacophore>")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_pharm3d(features, path):
    """Pickle an RDKit ``Pharmacophore`` built from the consensus features."""
    from rdkit.Chem import ChemicalFeatures
    from rdkit.Chem.Pharm3D import Pharmacophore
    from rdkit.Geometry import Point3D

    feats = [
        ChemicalFeatures.FreeChemicalFeature(
            FAMILY_CODE.get(f["family"], "H"),
            f["family"],
            Point3D(f["x"], f["y"], f["z"]),
        )
        for f in features
    ]
    pcophore = Pharmacophore.Pharmacophore(feats)
    with open(path, "wb") as fh:
        pickle.dump(pcophore, fh)


def _write_pymol(features, path):
    """Write a PyMOL command script drawing each feature as a sphere."""
    lines = [
        "# pharmaco consensus pharmacophore — open with: pymol view_pharmacophore.pml",
        "bg_color white",
    ]
    for i, f in enumerate(features):
        code = FAMILY_CODE.get(f["family"], "H")
        color = FAMILY_COLOR.get(f["family"], "grey")
        obj = f"phar_{code}_{i}"
        lines.append(
            f"pseudoatom {obj}, pos=[{f['x']:.3f}, {f['y']:.3f}, "
            f"{f['z']:.3f}], vdw={f['radius']:.3f}, color={color}, "
            f"label={code}"
        )
    lines += [
        "show spheres, phar_*",
        "set sphere_scale, 1.0, phar_*",
        "set sphere_transparency, 0.4, phar_*",
        "set label_size, 16",
        "zoom phar_*",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def run(ws: Workspace, cfg: Config):
    """Export the consensus pharmacophore in all four formats."""
    consensus = ws.require("consensus")
    features = consensus["features"]
    target = ws.get("target", {})

    name = "pharmaco_" + (target.get("uniprot") or "consensus")
    meta = {
        "name": name,
        "uniprot": target.get("uniprot"),
        "n_features": len(features),
        "n_site_ligands": consensus["n_ligands"],
        "reference_structure": ws.get("align", {}).get("reference"),
        "consensus_method": consensus["method"],
    }

    out = ws.output_dir
    paths = {
        "json": os.path.join(out, "pharmacophore.json"),
        "ligandscout_pml": os.path.join(out, "pharmacophore.pml"),
        "rdkit_pharm3d": os.path.join(out, "pharmacophore_pharm3d.pkl"),
        "pymol": os.path.join(out, "view_pharmacophore.pml"),
    }

    _write_json(features, meta, paths["json"])
    _write_ligandscout(features, name, paths["ligandscout_pml"])
    _write_pymol(features, paths["pymol"])
    try:
        _write_pharm3d(features, paths["rdkit_pharm3d"])
    except Exception as exc:  # non-fatal: the other three still land
        log.warning("RDKit Pharm3D export failed: %s", exc)
        paths.pop("rdkit_pharm3d")

    rel = {k: os.path.relpath(v, ws.path) for k, v in paths.items()}
    ws.set("export", {"files": rel})
    log.info("export: wrote %d file(s) to %s", len(rel), out)
    for k, v in rel.items():
        log.info("  %-16s %s", k, v)
    return {"files": rel}
