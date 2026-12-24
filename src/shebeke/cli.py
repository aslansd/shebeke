"""Command-line interface for shebeke (شبکه) v0.2.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .service import ShebekeService
from .store import fetch_afdb_metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shebeke",
        description="shebeke (شبکه) v0.2.0: On-device AlphaFold proteome-scale dimer & interactome auditor.",
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="Path to local SQLite store (default: in-memory seeded with curated offline demo).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("seed", help="Create/seed a local SQLite store with the curated offline interactome.")
    p_seed.add_argument("--out", required=True, help="Output SQLite path (e.g., shebeke.db)")

    p_ing = sub.add_parser("ingest", help="Ingest precomputed AFDB 2026 dimers from CSV/TSV/JSONL/Parquet.")
    p_ing.add_argument("file", help="Input dimer table file")
    p_ing.add_argument("--out", required=True, help="SQLite store path")

    p_cif = sub.add_parser("audit-cif", help="Audit a real mmCIF/PDB structure + AF2/AF3/ColabFold PAE JSON directly.")
    p_cif.add_argument("structure", help="Path to .cif or .pdb file")
    p_cif.add_argument("pae", help="Path to PAE .json file")
    p_cif.add_argument("--chain-a", default=None)
    p_cif.add_argument("--chain-b", default=None)
    p_cif.add_argument("--gene-a", default=None)
    p_cif.add_argument("--gene-b", default=None)
    p_cif.add_argument("--save", action="store_true", help="Persist scored complex into --db SQLite store")

    p_hub = sub.add_parser("hub", help="Audit steric XOR/AND competition and kilid phosphosite switches on a hub.")
    p_hub.add_argument("gene", help="Hub gene symbol (e.g., KRAS, CDK2, DLG4)")
    p_hub.add_argument("--include-abstained", action="store_true")

    p_rel = sub.add_parser("release", help="Simulate steric competitive-release bypass when one hub partner is inhibited.")
    p_rel.add_argument("hub", help="Hub gene symbol (e.g., KRAS)")
    p_rel.add_argument("--inhibit", required=True, help="Partner to inhibit (e.g., RAF1)")
    p_rel.add_argument("--cohort", default="kras_luad_tumor_vs_bystander")
    p_rel.add_argument("--fraction", type=float, default=0.85)

    p_gnd = sub.add_parser("ground", help="Ground calibrated dimers onto a paired Target vs Healthy cohort.")
    p_gnd.add_argument("--cohort", default="kras_luad_tumor_vs_bystander", help="Built-in cohort ID or path to .h5ad/.csv/.json")

    p_exp = sub.add_parser("export", help="Export a reproducible Markdown audit report with SHA-256 provenance.")
    p_exp.add_argument("--out", default=None, help="Optional output .md file path (prints to stdout if omitted)")

    p_af = sub.add_parser("fetch-afdb", help="Query post-June 2026 EMBL-EBI AlphaFold DB predictions API for a UniProt ID.")
    p_af.add_argument("uniprot_id", help="UniProt accession (e.g., P01116)")

    p_srv = sub.add_parser("serve", help="Launch the zero-CDN localhost FastAPI workbench.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8776)
    p_srv.add_argument("--ollama-url", default=None, help="Optional local Ollama URL (e.g., http://127.0.0.1:11434)")
    p_srv.add_argument("--ollama-model", default="functiongemma")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "seed":
        svc = ShebekeService(db_path=args.out, seed_if_empty=False)
        n = svc.store.seed_demo()
        svc.close()
        print(json.dumps({"status": "seeded", "db": args.out, "count": n}, indent=2))
        return 0

    if args.command == "ingest":
        svc = ShebekeService(db_path=args.out, seed_if_empty=False)
        n = svc.store.ingest_file(args.file)
        svc.close()
        print(json.dumps({"status": "ingested", "db": args.out, "count": n}, indent=2))
        return 0

    if args.command == "audit-cif":
        s_path = Path(args.structure)
        p_path = Path(args.pae)
        svc = ShebekeService(db_path=args.db, seed_if_empty=(args.db == ":memory:"))
        res = svc.audit_cif_pae(
            structure_text=s_path.read_text(encoding="utf-8"),
            pae_json_text=p_path.read_text(encoding="utf-8"),
            filename=s_path.name,
            chain_a_id=args.chain_a,
            chain_b_id=args.chain_b,
            chain_a_gene=args.gene_a,
            chain_b_gene=args.gene_b,
            save_to_store=args.save,
        )
        svc.close()
        res.pop("pae_heatmap", None)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "hub":
        svc = ShebekeService(db_path=args.db, seed_if_empty=True)
        res = svc.audit_hub(args.gene, include_abstained=args.include_abstained)
        svc.close()
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "release":
        svc = ShebekeService(db_path=args.db, seed_if_empty=True)
        res = svc.simulate_steric_release(
            hub_gene=args.hub,
            inhibited_partner=args.inhibit,
            cohort_id=args.cohort,
            inhibition_fraction=args.fraction,
        )
        svc.close()
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ground":
        svc = ShebekeService(db_path=args.db, seed_if_empty=True)
        cohort_arg = args.cohort
        if Path(cohort_arg).exists():
            prof = svc.load_cohort_file(cohort_arg)
            cohort_id = prof.cohort_id
        else:
            cohort_id = cohort_arg
        res = svc.ground_cohort(cohort_id)
        svc.close()
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export":
        svc = ShebekeService(db_path=args.db, seed_if_empty=True)
        rep = svc.export_report()
        svc.close()
        if args.out:
            Path(args.out).write_text(rep["markdown"], encoding="utf-8")
            print(json.dumps({"status": "exported", "out": args.out, "run_id": rep["provenance"]["run_id"]}, indent=2))
        else:
            print(rep["markdown"])
        return 0

    if args.command == "fetch-afdb":
        data = fetch_afdb_metadata(args.uniprot_id)
        print(json.dumps(data, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn
        from .server import create_app

        app = create_app(
            db_path=args.db,
            seed_if_empty=True,
            ollama_url=args.ollama_url,
            ollama_model=args.ollama_model,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
