"""Stage 6 — extract 3D pharmacophore features from the site ligands.

For each ligand copy in the chosen site the deposited coordinates are
combined with the CCD reference SMILES: PDB files carry no reliable bond
orders, so ``AssignBondOrdersFromTemplate`` re-perceives them. RDKit's
feature factory then maps interaction points (donors, acceptors, aromatics,
hydrophobes) onto the real bound pose.
"""

import logging
import os

from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco.features")


def _feature_factory(fdef_setting):
    """Build an RDKit chemical-feature factory."""
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    if fdef_setting in (None, "", "default"):
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    else:
        fdef = fdef_setting
    if not os.path.exists(fdef):
        raise FileNotFoundError(f"Feature definition file not found: {fdef}")
    return ChemicalFeatures.BuildFeatureFactory(fdef)


def _ligand_mol(pdb_path, smiles):
    """Load a ligand from PDB and re-assign bond orders from a SMILES template.

    Returns a sanitised RDKit mol (with the deposited 3D conformer), or
    ``None`` if perception fails (missing atoms, template mismatch, ...).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    raw = Chem.MolFromPDBFile(pdb_path, sanitize=False, removeHs=True)
    template = Chem.MolFromSmiles(smiles)
    if raw is None or template is None:
        return None
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template, raw)
        Chem.SanitizeMol(mol)
    except (ValueError, RuntimeError):
        return None
    if mol.GetNumConformers() == 0:
        return None
    return mol


def run(ws: Workspace, cfg: Config):
    """Collect pharmacophore feature points from every site ligand."""
    from MDAnalysis import Universe
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

    sites = ws.require("sites")
    ligand_info = ws.require("curate")["ligands"]
    aligned = ws.require("align")["aligned"]
    instances = {i["idx"]: i for i in sites["instances"]}

    factory = _feature_factory(cfg.features.fdef)
    families = set(cfg.features.families)

    points = []
    n_ok, n_failed = 0, 0
    universes = {}

    for idx in sites["site_instances"]:
        inst = instances[idx]
        pdb_id = inst["pdb_id"]
        smiles = ligand_info.get(inst["resname"], {}).get("smiles")
        if not smiles:
            n_failed += 1
            continue

        # Extract just this ligand copy to its own PDB file.
        if pdb_id not in universes:
            universes[pdb_id] = Universe(
                os.path.join(ws.path, aligned[pdb_id]["path"])
            )
        sel = (
            f"resname {inst['resname']} and resid {inst['resid']} "
            f"and segid {inst['segid']}"
        )
        ag = universes[pdb_id].select_atoms(sel)
        if len(ag) == 0:
            n_failed += 1
            continue
        lig_path = os.path.join(
            ws.ligands_dir, f"{pdb_id}_{inst['resname']}_{inst['resid']}.pdb"
        )
        ag.write(lig_path)

        mol = _ligand_mol(lig_path, smiles)
        if mol is None:
            log.warning(
                "feature perception failed for %s %s%d — skipped.",
                pdb_id, inst["resname"], inst["resid"],
            )
            n_failed += 1
            continue

        for feat in factory.GetFeaturesForMol(mol):
            family = feat.GetFamily()
            if family not in families:
                continue
            pos = feat.GetPos()
            points.append(
                {
                    "family": family,
                    "type": feat.GetType(),
                    "pos": [round(pos.x, 3), round(pos.y, 3), round(pos.z, 3)],
                    "instance_idx": idx,
                    "pdb_id": pdb_id,
                    "resname": inst["resname"],
                }
            )
        n_ok += 1

    if n_ok == 0:
        raise RuntimeError(
            "No site ligand yielded features — bond perception failed for "
            "all copies. Check the curated SMILES."
        )

    families_present = sorted({p["family"] for p in points})
    result = {
        "points": points,
        "n_points": len(points),
        "n_ligands": n_ok,
        "n_failed": n_failed,
        "families_present": families_present,
    }
    ws.set("features", result)
    log.info(
        "features: %d point(s) from %d ligand(s) (%d failed); families: %s",
        len(points), n_ok, n_failed, ", ".join(families_present),
    )
    return result
