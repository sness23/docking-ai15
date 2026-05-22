"""Command-line interface for the pharmaco pipeline."""

import argparse
import logging
import os
import sys

from . import STAGES, __version__
from .config import Config
from .pipeline import run_pipeline, run_stage
from .workspace import Workspace

log = logging.getLogger("pharmaco")

# Stages that initialise a run from a target; the rest resume an existing one.
_INIT_STAGES = {"run", "query"}


def _build_parser():
    p = argparse.ArgumentParser(
        prog="pharmaco",
        description="Build a 3D consensus pharmacophore model from PDB data.",
    )
    p.add_argument("--version", action="version", version=f"pharmaco {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--workdir", help="run directory (default: runs/<target>)")
        sp.add_argument("--config", help="path to a config.yaml")
        sp.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    def add_target(sp):
        g = sp.add_mutually_exclusive_group(required=True)
        g.add_argument("--uniprot", help="UniProt accession to search the PDB for")
        g.add_argument("--pdb", help="comma-separated list of PDB ids to use directly")

    run_p = sub.add_parser("run", help="run the full pipeline end to end")
    add_target(run_p)
    add_common(run_p)

    query_p = sub.add_parser("query", help="stage 1: find candidate structures")
    add_target(query_p)
    add_common(query_p)

    for stage in ("fetch", "curate", "align", "sites", "features",
                  "consensus", "validate", "export"):
        sp = sub.add_parser(stage, help=f"stage: {stage} (resumes a run)")
        add_common(sp)

    return p


def _resolve_workdir(args):
    if args.workdir:
        return args.workdir
    if getattr(args, "uniprot", None):
        return os.path.join("runs", args.uniprot)
    if getattr(args, "pdb", None):
        return os.path.join("runs", args.pdb.split(",")[0].strip().upper())
    return os.path.join("runs", "pharmaco")


def _target_from_args(args):
    if getattr(args, "uniprot", None):
        return {"uniprot": args.uniprot.strip()}
    return {"pdb_ids": [x.strip().upper() for x in args.pdb.split(",") if x.strip()]}


def main(argv=None):
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = Config.load(args.config)
    ws = Workspace(_resolve_workdir(args))

    try:
        if args.command in _INIT_STAGES:
            ws.create()
            ws.set("target", _target_from_args(args))
            if args.command == "run":
                run_pipeline(ws, cfg)
            else:
                run_stage("query", ws, cfg)
        else:
            ws.load()
            run_stage(args.command, ws, cfg)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130

    if args.command in ("run", "export"):
        files = ws.get("export", {}).get("files", {})
        print(f"\nDone. Workspace: {ws.path}")
        for kind, rel in files.items():
            print(f"  {kind:16s} {os.path.join(ws.path, rel)}")
    else:
        print(f"\nStage '{args.command}' complete. Workspace: {ws.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
