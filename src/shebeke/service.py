"""Unified application service orchestrating store, metrics, cif, calibration, steric, context & bridges."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from .bridges import FunctionGemmaRouter, KilidDermanBridge, ProvenanceLedger, render_markdown_report
from .calibration import CalibrationTier, calibrate_dimer
from .cif import audit_structure_and_pae, downsample_pae_grid
from .context import CellularExpressionProfile, builtin_cohorts, ground_interactome_paired, load_expression_cohort
from .metrics import score_dimer_matrices
from .steric import audit_hub_competition, detect_phosphosite_collisions, simulate_competitive_release
from .store import DimerRecord, ShebekeStore


DEFAULT_KILID_PHOSPHOSITES: List[Dict[str, Any]] = [
    {"substrate_gene": "CDK2", "site": "T160", "kinase": "CDK7", "kilid_tier": "DIRECT_CANDIDATE", "mode": "recruit"},
    {"substrate_gene": "EGFR", "site": "Y1068", "kinase": "EGFR", "kilid_tier": "DIRECT_CANDIDATE", "mode": "recruit"},
    {"substrate_gene": "TP53", "site": "T18", "kinase": "CHEK2", "kilid_tier": "DIRECT_CANDIDATE", "mode": "disrupt"},
    {"substrate_gene": "GRIN2B", "site": "S1480", "kinase": "CSNK2A1", "kilid_tier": "DIRECT_CANDIDATE", "mode": "disrupt"},
    {"substrate_gene": "PRKN", "site": "S65", "kinase": "PINK1", "kilid_tier": "SINGLETON_RESCUE", "mode": "recruit"},
]


class ShebekeService:
    """Core backend service consumed by FastAPI routes, CLI, and Python callers."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        seed_if_empty: bool = True,
        ollama_url: Optional[str] = None,
        ollama_model: str = "functiongemma",
    ):
        self.store = ShebekeStore(db_path=db_path)
        if seed_if_empty and self.store.count() == 0:
            self.store.seed_demo()
        self.cohorts: Dict[str, CellularExpressionProfile] = builtin_cohorts()
        self.bridge = KilidDermanBridge()
        self.router = FunctionGemmaRouter(ollama_url=ollama_url, model=ollama_model)
        self.ledger = ProvenanceLedger()

    def close(self) -> None:
        self.store.close()

    def overview(self) -> Dict[str, Any]:
        dimers = self.store.list_dimers(limit=5000)
        tiers: Dict[str, int] = {t.value: 0 for t in CalibrationTier}
        pathways: Dict[str, int] = {}
        sources: Dict[str, int] = {}
        for d in dimers:
            cal = d.calibrate()
            tiers[cal.tier.value] += 1
            pathways[d.pathway] = pathways.get(d.pathway, 0) + 1
            sources[d.dataset_source] = sources.get(d.dataset_source, 0) + 1
        return {
            "version": "0.2.0",
            "total_dimers": len(dimers),
            "tier_counts": tiers,
            "pathways": pathways,
            "dataset_sources": sources,
            "hubs": self.store.list_hubs()[:20],
            "cohorts": [
                {
                    "cohort_id": c.cohort_id,
                    "target_label": c.target_label,
                    "healthy_label": c.healthy_label,
                    "description": c.description,
                }
                for c in self.cohorts.values()
            ],
            "daftar_hooked": self.ledger.daftar_available,
            "ollama_configured": bool(self.router.ollama_url),
        }

    def list_dimers(
        self,
        gene: Optional[str] = None,
        pathway: Optional[str] = None,
        complex_type: Optional[str] = None,
        limit: int = 500,
    ) -> Dict[str, Any]:
        records = self.store.list_dimers(gene=gene, pathway=pathway, complex_type=complex_type, limit=limit)
        items = [r.to_dict(include_calibration=True) for r in records]
        receipt = self.ledger.record(
            "list_dimers",
            {"gene": gene, "pathway": pathway, "complex_type": complex_type, "limit": limit},
            {"count": len(items), "ids": [x["complex_id"] for x in items]},
            summary={"returned": len(items)},
        )
        return {"dimers": items, "provenance": receipt.to_dict()}

    def audit_hub(
        self,
        hub_gene: str,
        include_abstained: bool = False,
        phosphosites: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        dimers = self.store.list_dimers(gene=hub_gene, limit=1000)
        audit = audit_hub_competition(hub_gene, dimers, include_abstained=include_abstained)
        sites = DEFAULT_KILID_PHOSPHOSITES if phosphosites is None else list(phosphosites)
        collisions = detect_phosphosite_collisions(dimers, sites)
        payload = audit.to_dict()
        payload["phosphosite_collisions"] = [c.to_dict() for c in collisions]
        receipt = self.ledger.record(
            "audit_hub",
            {"hub_gene": hub_gene.upper(), "include_abstained": include_abstained},
            payload,
            summary={
                "hub": hub_gene.upper(),
                "retained": audit.retained_edges,
                "max_assembly_size": len(audit.max_simultaneous_assembly),
                "xor_pairs": audit.xor_clique_count,
            },
        )
        payload["provenance"] = receipt.to_dict()
        return payload

    def simulate_steric_release(
        self,
        hub_gene: str,
        inhibited_partner: str,
        cohort_id: Optional[str] = None,
        inhibition_fraction: float = 0.85,
    ) -> Dict[str, Any]:
        dimers = self.store.list_dimers(gene=hub_gene, limit=1000)
        expr: Optional[Dict[str, float]] = None
        if cohort_id and cohort_id in self.cohorts:
            expr = self.cohorts[cohort_id].target_expression
        res = simulate_competitive_release(
            hub_gene=hub_gene,
            dimers=dimers,
            inhibited_partner=inhibited_partner,
            expression=expr,
            inhibition_fraction=inhibition_fraction,
        )
        receipt = self.ledger.record(
            "steric_release",
            {
                "hub_gene": hub_gene.upper(),
                "inhibited_partner": inhibited_partner.upper(),
                "cohort_id": cohort_id,
                "inhibition_fraction": inhibition_fraction,
            },
            res,
            summary={"bypass_partners": res["bypass_escape_partners"]},
        )
        res["provenance"] = receipt.to_dict()
        return res

    def ground_cohort(self, cohort_id: str) -> Dict[str, Any]:
        if cohort_id not in self.cohorts:
            raise KeyError(f"Unknown cohort '{cohort_id}'. Available: {sorted(self.cohorts)}")
        cohort = self.cohorts[cohort_id]
        dimers = self.store.list_dimers(limit=5000)
        grounded = [e.to_dict() for e in ground_interactome_paired(dimers, cohort)]
        payload = {
            "cohort": cohort.to_dict(),
            "grounded_edges": grounded,
        }
        receipt = self.ledger.record(
            "ground_cohort",
            {"cohort_id": cohort_id},
            {"count": len(grounded), "top_edges": [g["complex_id"] for g in grounded[:5]]},
            summary={"cohort": cohort_id, "target_enriched": sum(1 for g in grounded if g["context_verdict"] == "TARGET_ENRICHED")},
        )
        payload["provenance"] = receipt.to_dict()
        return payload

    def load_cohort_file(self, path: str | Path, target_group: str = "tumor", healthy_group: str = "healthy") -> CellularExpressionProfile:
        prof = load_expression_cohort(path, target_group=target_group, healthy_group=healthy_group)
        self.cohorts[prof.cohort_id] = prof
        return prof

    def score_custom_pae(
        self,
        pae_full: List[List[float]],
        len_a: int,
        coords_a: List[List[float]],
        coords_b: List[List[float]],
        plddt_a: List[float],
        plddt_b: List[float],
        pae_cutoff: float = 10.0,
        ipsae_dist_cutoff: Optional[float] = 15.0,
    ) -> Dict[str, Any]:
        pae_arr = np.asarray(pae_full, dtype=np.float64)
        metrics = score_dimer_matrices(
            pae_full=pae_arr,
            len_a=int(len_a),
            coords_a=np.asarray(coords_a, dtype=np.float64),
            coords_b=np.asarray(coords_b, dtype=np.float64),
            plddt_a=plddt_a,
            plddt_b=plddt_b,
            pae_cutoff=pae_cutoff,
            ipsae_dist_cutoff=ipsae_dist_cutoff,
        )
        cal = calibrate_dimer(
            pdockq2_min=metrics.pdockq2_min,
            ipsae_min=metrics.ipsae_min,
            ipsae_max=metrics.ipsae_max,
            lis_mean=metrics.lis_mean,
            iptm=metrics.iptm_proxy,
            interface_plddt=metrics.interface_plddt,
            n_contacts_8a=metrics.n_contacts_8a,
        )
        payload = {
            "metrics": metrics.to_dict(),
            "calibration": cal.to_dict(),
            "pae_heatmap": downsample_pae_grid(pae_arr, max_bins=36),
            "chain_a_fraction": round(int(len_a) / float(pae_arr.shape[0]), 4),
        }
        receipt = self.ledger.record(
            "score_custom_pae",
            {"len_a": len_a, "len_b": len(pae_full) - len_a, "pae_cutoff": pae_cutoff},
            {"metrics": payload["metrics"], "calibration": payload["calibration"]},
            summary={"tier": cal.tier.value, "ipsae_max": metrics.ipsae_max, "pdockq2_min": metrics.pdockq2_min},
        )
        payload["provenance"] = receipt.to_dict()
        return payload

    def audit_cif_pae(
        self,
        structure_text: str,
        pae_json_text: str,
        filename: str = "model.cif",
        chain_a_id: Optional[str] = None,
        chain_b_id: Optional[str] = None,
        chain_a_gene: Optional[str] = None,
        chain_b_gene: Optional[str] = None,
        complex_id: Optional[str] = None,
        dataset_source: str = "LOCAL_CIF_AUDIT",
        pathway: str = "uploaded_structures",
        save_to_store: bool = False,
    ) -> Dict[str, Any]:
        payload = audit_structure_and_pae(
            structure_text=structure_text,
            pae_json_text=pae_json_text,
            filename=filename,
            chain_a_id=chain_a_id,
            chain_b_id=chain_b_id,
        )
        saved_id: Optional[str] = None
        if save_to_store:
            m = payload["metrics"]
            ga = (chain_a_gene or f"CHAIN_{payload['chain_a_id']}").upper()
            gb = (chain_b_gene or f"CHAIN_{payload['chain_b_id']}").upper()
            cid = complex_id or f"LOCAL-{ga}-{gb}-{Path(filename).stem[:16]}"
            rec = DimerRecord(
                complex_id=cid,
                chain_a_uniprot=ga,
                chain_a_gene=ga,
                chain_b_uniprot=gb,
                chain_b_gene=gb,
                complex_type="homodimer" if ga == gb else "heterodimer",
                dataset_source=dataset_source,
                pdockq2_min=m["pdockq2_min"],
                ipsae_min=m["ipsae_min"],
                ipsae_max=m["ipsae_max"],
                lis_mean=m["lis_mean"],
                iptm=m["iptm_proxy"],
                interface_plddt=m["interface_plddt"],
                n_contacts_8a=m["n_contacts_8a"],
                chain_a_interface_residues=m["chain_a_interface_residues"],
                chain_b_interface_residues=m["chain_b_interface_residues"],
                chain_a_compartments=["cytosol"],
                chain_b_compartments=["cytosol"],
                pathway=pathway,
                chain_a_disorder_frac=payload["chain_a_disorder_frac"],
                chain_b_disorder_frac=payload["chain_b_disorder_frac"],
                notes=f"Audited directly from {filename} ({payload['chain_a_id']}:{payload['chain_b_id']})",
            )
            self.store.upsert_many([rec])
            saved_id = cid
        payload["saved_complex_id"] = saved_id
        receipt = self.ledger.record(
            "audit_cif_pae",
            {"filename": filename, "chain_a": payload["chain_a_id"], "chain_b": payload["chain_b_id"], "saved": saved_id},
            {"metrics": payload["metrics"], "calibration": payload["calibration"]},
            summary={"tier": payload["calibration"]["tier"], "saved_complex_id": saved_id},
        )
        payload["provenance"] = receipt.to_dict()
        return payload

    def run_bridge_rewiring(
        self,
        cohort_id: str,
        drug_name: str,
        target_gene_deltas: Dict[str, float],
        healthy_gene_deltas: Optional[Dict[str, float]] = None,
        kilid_phosphosites: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if cohort_id not in self.cohorts:
            raise KeyError(f"Unknown cohort '{cohort_id}'")
        dimers = self.store.list_dimers(limit=5000)
        sites = DEFAULT_KILID_PHOSPHOSITES if kilid_phosphosites is None else list(kilid_phosphosites)
        res = self.bridge.simulate_rewiring(
            dimers=dimers,
            cohort=self.cohorts[cohort_id],
            drug_name=drug_name,
            target_gene_deltas=target_gene_deltas,
            healthy_gene_deltas=healthy_gene_deltas,
            kilid_phosphosites=sites,
        )
        receipt = self.ledger.record(
            "bridge_rewiring",
            {"cohort_id": cohort_id, "drug_name": drug_name, "target_gene_deltas": target_gene_deltas},
            {"pareto_ids": res["pareto_frontier_ids"], "n_collisions": len(res["phospho_interface_collisions"])},
            summary={"drug": drug_name, "pareto_count": len(res["pareto_frontier_ids"])},
        )
        res["provenance"] = receipt.to_dict()
        return res

    def query_router(self, prompt: str) -> Dict[str, Any]:
        hubs = [h["gene"] for h in self.store.list_hubs()]
        decision = self.router.route(prompt, known_genes=hubs, known_cohorts=list(self.cohorts.keys()))
        if not decision["allowed"]:
            return {"decision": decision, "result": None}

        tool = decision["tool"]
        args = decision["arguments"]
        if tool == "list_dimers":
            result = self.list_dimers(gene=args.get("gene"))
        elif tool == "audit_hub":
            result = self.audit_hub(hub_gene=args["hub_gene"])
        elif tool == "steric_release":
            result = self.simulate_steric_release(
                hub_gene=args["hub_gene"],
                inhibited_partner=args["inhibited_partner"],
                cohort_id=args.get("cohort_id"),
            )
        elif tool == "ground_cohort":
            result = self.ground_cohort(cohort_id=args["cohort_id"])
        elif tool == "bridge_rewiring":
            focus = args.get("focus_gene", "KRAS")
            result = self.run_bridge_rewiring(
                cohort_id=args["cohort_id"],
                drug_name=args["drug_name"],
                target_gene_deltas={focus: -1.8, "CDK2": -1.2},
            )
        elif tool == "list_provenance":
            result = {"receipts": self.ledger.recent(limit=args.get("limit", 15))}
        else:
            result = None
        return {"decision": decision, "result": result}

    def export_report(self) -> Dict[str, Any]:
        ov = self.overview()
        dimers = [r.to_dict(include_calibration=True) for r in self.store.list_dimers(limit=5000)]
        receipts = self.ledger.recent(limit=50)
        md = render_markdown_report(ov, dimers, receipts)
        receipt = self.ledger.record(
            "export_report",
            {"n_dimers": len(dimers)},
            {"markdown_len": len(md)},
            summary={"exported_dimers": len(dimers)},
        )
        return {
            "markdown": md,
            "overview": ov,
            "provenance": receipt.to_dict(),
        }
