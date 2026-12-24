"""Zero-CDN Localhost FastAPI Workbench (`shebeke serve --port 8776`).

NOTE: All Pydantic request models are intentionally declared at module scope
(never nested inside `create_app`) so FastAPI's type-hint resolution works
cleanly under Python 3.10–3.14 and PEP 563 (`from __future__ import annotations`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .service import ShebekeService

STATIC_DIR = Path(__file__).parent / "static"


class CustomPAERequest(BaseModel):
    pae_full: List[List[float]]
    len_a: int
    coords_a: List[List[float]]
    coords_b: List[List[float]]
    plddt_a: List[float]
    plddt_b: List[float]
    pae_cutoff: float = 10.0
    ipsae_dist_cutoff: Optional[float] = 15.0


class CifPaeAuditRequest(BaseModel):
    structure_text: str
    pae_json_text: str
    filename: str = "model.cif"
    chain_a_id: Optional[str] = None
    chain_b_id: Optional[str] = None
    chain_a_gene: Optional[str] = None
    chain_b_gene: Optional[str] = None
    complex_id: Optional[str] = None
    save_to_store: bool = False


class StericReleaseRequest(BaseModel):
    hub_gene: str = "KRAS"
    inhibited_partner: str = "RAF1"
    cohort_id: Optional[str] = "kras_luad_tumor_vs_bystander"
    inhibition_fraction: float = Field(default=0.85, ge=0.0, le=1.0)


class BridgeRewiringRequest(BaseModel):
    cohort_id: str = "kras_luad_tumor_vs_bystander"
    drug_name: str = "sotorasib_plus_cdk2i"
    target_gene_deltas: Dict[str, float] = Field(default_factory=lambda: {"KRAS": -2.1, "CDK2": -1.4})
    healthy_gene_deltas: Optional[Dict[str, float]] = None
    kilid_phosphosites: Optional[List[Dict[str, Any]]] = None


class RouterQueryRequest(BaseModel):
    prompt: str


def create_app(
    db_path: str | Path = ":memory:",
    seed_if_empty: bool = True,
    ollama_url: Optional[str] = None,
    ollama_model: str = "functiongemma",
):
    """Build the FastAPI application serving both REST endpoints and the 0-CDN UI."""
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.responses import HTMLResponse, PlainTextResponse

    app = FastAPI(
        title="shebeke (شبکه) — Proteome-Scale AlphaFold Dimer & Interactome Auditor",
        version="0.2.0",
    )
    svc = ShebekeService(
        db_path=db_path,
        seed_if_empty=seed_if_empty,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
    )
    app.state.service = svc

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/overview")
    def api_overview() -> Dict[str, Any]:
        return svc.overview()

    @app.get("/api/dimers")
    def api_dimers(
        gene: Optional[str] = None,
        pathway: Optional[str] = None,
        complex_type: Optional[str] = None,
        limit: int = 500,
    ) -> Dict[str, Any]:
        return svc.list_dimers(gene=gene, pathway=pathway, complex_type=complex_type, limit=limit)

    @app.get("/api/hub/{hub_gene}")
    def api_hub(hub_gene: str, include_abstained: bool = False) -> Dict[str, Any]:
        return svc.audit_hub(hub_gene=hub_gene, include_abstained=include_abstained)

    @app.post("/api/steric-release")
    def api_steric_release(req: StericReleaseRequest) -> Dict[str, Any]:
        try:
            return svc.simulate_steric_release(
                hub_gene=req.hub_gene,
                inhibited_partner=req.inhibited_partner,
                cohort_id=req.cohort_id,
                inhibition_fraction=req.inhibition_fraction,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/ground/{cohort_id}")
    def api_ground(cohort_id: str) -> Dict[str, Any]:
        try:
            return svc.ground_cohort(cohort_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/score-pae")
    def api_score_pae(req: CustomPAERequest) -> Dict[str, Any]:
        try:
            return svc.score_custom_pae(
                pae_full=req.pae_full,
                len_a=req.len_a,
                coords_a=req.coords_a,
                coords_b=req.coords_b,
                plddt_a=req.plddt_a,
                plddt_b=req.plddt_b,
                pae_cutoff=req.pae_cutoff,
                ipsae_dist_cutoff=req.ipsae_dist_cutoff,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/audit-cif")
    def api_audit_cif(req: CifPaeAuditRequest) -> Dict[str, Any]:
        try:
            return svc.audit_cif_pae(
                structure_text=req.structure_text,
                pae_json_text=req.pae_json_text,
                filename=req.filename,
                chain_a_id=req.chain_a_id,
                chain_b_id=req.chain_b_id,
                chain_a_gene=req.chain_a_gene,
                chain_b_gene=req.chain_b_gene,
                complex_id=req.complex_id,
                save_to_store=req.save_to_store,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bridge/rewire")
    def api_bridge(req: BridgeRewiringRequest) -> Dict[str, Any]:
        try:
            return svc.run_bridge_rewiring(
                cohort_id=req.cohort_id,
                drug_name=req.drug_name,
                target_gene_deltas=req.target_gene_deltas,
                healthy_gene_deltas=req.healthy_gene_deltas,
                kilid_phosphosites=req.kilid_phosphosites,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/router")
    def api_router(req: RouterQueryRequest) -> Dict[str, Any]:
        return svc.query_router(req.prompt)

    @app.get("/api/export/report")
    def api_export_report(format: str = "json") -> Any:
        rep = svc.export_report()
        if format.lower() == "markdown":
            return PlainTextResponse(rep["markdown"], media_type="text/markdown")
        return rep

    @app.get("/api/provenance")
    def api_provenance(limit: int = 25) -> Dict[str, Any]:
        return {"receipts": svc.ledger.recent(limit=limit), "daftar_hooked": svc.ledger.daftar_available}

    return app
