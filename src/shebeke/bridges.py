"""Multi-scale bridges (kilid + derman), FunctionGemma router guardrails, and daftar provenance."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

from .calibration import CalibrationTier
from .context import CellularExpressionProfile, ground_interactome_paired
from .steric import detect_phosphosite_collisions
from .store import DimerRecord


# ---------------------------------------------------------------------------
# 1. Immutable daftar-compatible SHA-256 Provenance Ledger
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProvenanceReceipt:
    run_id: str
    timestamp_utc: str
    action: str
    params_sha256: str
    result_sha256: str
    daftar_hooked: bool
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ProvenanceLedger:
    """Records immutable SHA-256 run receipts; auto-integrates with `daftar` if installed."""

    def __init__(self, max_entries: int = 200):
        self._entries: List[ProvenanceReceipt] = []
        self._max_entries = max_entries
        try:
            import daftar  # type: ignore  # noqa: F401
            self._daftar_available = True
        except ImportError:
            self._daftar_available = False

    @property
    def daftar_available(self) -> bool:
        return self._daftar_available

    def record(self, action: str, params: Dict[str, Any], result: Any, summary: Optional[Dict[str, Any]] = None) -> ProvenanceReceipt:
        ts = datetime.now(timezone.utc).isoformat()
        p_hash = _canonical_sha256(params)
        r_hash = _canonical_sha256(result)
        run_id = f"shb-{hashlib.sha256(f'{action}:{p_hash}:{r_hash}:{ts}'.encode()).hexdigest()[:10]}"
        receipt = ProvenanceReceipt(
            run_id=run_id,
            timestamp_utc=ts,
            action=action,
            params_sha256=p_hash,
            result_sha256=r_hash,
            daftar_hooked=self._daftar_available,
            summary=summary or {},
        )
        self._entries.append(receipt)
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]
        return receipt

    def recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in reversed(self._entries[-limit:])]


# ---------------------------------------------------------------------------
# 2. Multi-scale kilid + derman Bridge (Interactome Rewiring & Pareto Frontier)
# ---------------------------------------------------------------------------

class KilidDermanBridge:
    """Couples shebeke dimer interfaces with kilid phosphosite switches and derman perturbation deltas."""

    def simulate_rewiring(
        self,
        dimers: Sequence[DimerRecord],
        cohort: CellularExpressionProfile,
        drug_name: str,
        target_gene_deltas: Dict[str, float],
        healthy_gene_deltas: Optional[Dict[str, float]] = None,
        kilid_phosphosites: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        baseline = {e.complex_id: e for e in ground_interactome_paired(dimers, cohort)}
        h_deltas = healthy_gene_deltas or {k: v * 0.35 for k, v in target_gene_deltas.items()}

        perturbed_target = dict(cohort.target_expression)
        for g, delta in target_gene_deltas.items():
            gu = g.upper()
            perturbed_target[gu] = max(0.0, perturbed_target.get(gu, 0.0) + float(delta))

        perturbed_healthy = dict(cohort.healthy_expression)
        for g, delta in h_deltas.items():
            gu = g.upper()
            perturbed_healthy[gu] = max(0.0, perturbed_healthy.get(gu, 0.0) + float(delta))

        perturbed_cohort = CellularExpressionProfile(
            cohort_id=f"{cohort.cohort_id}__post_{drug_name}",
            target_label=f"{cohort.target_label}+{drug_name}",
            healthy_label=f"{cohort.healthy_label}+{drug_name}",
            target_expression=perturbed_target,
            healthy_expression=perturbed_healthy,
        )
        post = {e.complex_id: e for e in ground_interactome_paired(dimers, perturbed_cohort)}

        collisions = detect_phosphosite_collisions(dimers, kilid_phosphosites or [])
        collision_by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for col in collisions:
            collision_by_cid.setdefault(col.complex_id, []).append(col.to_dict())

        site_modes = {
            (str(ps["substrate_gene"]).upper(), str(ps["site"])): str(ps.get("mode", "disrupt"))
            for ps in (kilid_phosphosites or [])
        }

        rewired: List[Dict[str, Any]] = []
        for rec in dimers:
            b = baseline[rec.complex_id]
            p = post[rec.complex_id]
            if b.calibration_tier == CalibrationTier.ABSTAIN_ARTIFACT.value:
                continue

            phospho_mult = 1.0
            hits = collision_by_cid.get(rec.complex_id, [])
            for h in hits:
                mode = site_modes.get((h["substrate_gene"], h["phosphosite"]), "disrupt")
                if h["collision_class"] == "DIRECT_INTERFACE_SWITCH":
                    phospho_mult *= 0.45 if mode == "disrupt" else 1.35
                else:
                    phospho_mult *= 0.75 if mode == "disrupt" else 1.15

            adj_target_flux = round(p.target_complex_flux * phospho_mult, 4)
            target_suppression = round(b.target_complex_flux - adj_target_flux, 4)
            healthy_collateral = round(abs(b.healthy_complex_flux - p.healthy_complex_flux), 4)
            pareto_utility = round(target_suppression - 1.25 * healthy_collateral, 4)

            rewired.append(
                {
                    "complex_id": rec.complex_id,
                    "edge": f"{rec.chain_a_gene}–{rec.chain_b_gene}",
                    "pathway": rec.pathway,
                    "baseline_target_flux": b.target_complex_flux,
                    "post_target_flux": adj_target_flux,
                    "target_suppression": target_suppression,
                    "healthy_collateral": healthy_collateral,
                    "pareto_utility": pareto_utility,
                    "phospho_switches": hits,
                }
            )

        pareto_ids: List[str] = []
        for item in rewired:
            if item["target_suppression"] <= 0.0:
                continue
            dominated = any(
                (other["target_suppression"] >= item["target_suppression"]
                 and other["healthy_collateral"] <= item["healthy_collateral"]
                 and (other["target_suppression"] > item["target_suppression"]
                      or other["healthy_collateral"] < item["healthy_collateral"]))
                for other in rewired
            )
            if not dominated:
                pareto_ids.append(item["complex_id"])

        rewired.sort(key=lambda x: -x["pareto_utility"])
        return {
            "drug_name": drug_name,
            "cohort_id": cohort.cohort_id,
            "total_evaluated_complexes": len(rewired),
            "phospho_interface_collisions": [c.to_dict() for c in collisions],
            "pareto_frontier_ids": pareto_ids,
            "rewired_complexes": rewired,
        }


# ---------------------------------------------------------------------------
# 3. FunctionGemma Allowlist-Guarded Router (Optional Ollama + Deterministic Fallback)
# ---------------------------------------------------------------------------

ALLOWED_TOOLS = {
    "list_dimers",
    "audit_hub",
    "steric_release",
    "ground_cohort",
    "bridge_rewiring",
    "list_provenance",
}


class FunctionGemmaRouter:
    """Allowlist-guarded natural-language router matching kilid/derman/tabir.

    Optionally queries a local Ollama `functiongemma` endpoint when `ollama_url` is
    configured, then enforces strict post-parse allowlist validation and falls back
    deterministically offline if Ollama is unreachable.
    """

    def __init__(self, ollama_url: Optional[str] = None, model: str = "functiongemma"):
        self.ollama_url = ollama_url
        self.model = model

    def _try_ollama(self, prompt: str, known_genes: Sequence[str], known_cohorts: Sequence[str]) -> Optional[Dict[str, Any]]:
        if not self.ollama_url:
            return None
        sys_msg = (
            "Return ONLY a JSON object with keys 'tool' and 'arguments'. "
            f"Allowed tools: {sorted(ALLOWED_TOOLS)}. "
            f"Known genes: {list(known_genes)[:20]}. Known cohorts: {list(known_cohorts)}."
        )
        body = json.dumps(
            {
                "model": self.model,
                "prompt": f"{sys_msg}\nQuery: {prompt}\nJSON:",
                "stream": False,
                "format": "json",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url.rstrip('/')}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(raw.get("response", "{}"))
                if isinstance(parsed, dict) and parsed.get("tool") in ALLOWED_TOOLS and isinstance(parsed.get("arguments"), dict):
                    return parsed
        except Exception:
            return None
        return None

    def route(self, prompt: str, known_genes: Sequence[str], known_cohorts: Sequence[str]) -> Dict[str, Any]:
        q = prompt.strip()
        ql = q.lower()
        genes_upper = {g.upper() for g in known_genes}

        # Guardrail checked BEFORE any LLM or deterministic dispatch
        if any(w in ql for w in ("rm -rf", "drop table", "prescribe", "clinical dose", "patient diagnosis", "treatment plan")):
            return {
                "allowed": False,
                "tool": None,
                "arguments": {},
                "backend": "guardrail",
                "guardrail_reason": "Abstained: outside research structural-biology tool allowlist.",
            }

        ollama_hit = self._try_ollama(q, known_genes, known_cohorts)
        if ollama_hit is not None:
            return {
                "allowed": True,
                "tool": ollama_hit["tool"],
                "arguments": ollama_hit["arguments"],
                "backend": f"ollama:{self.model}",
                "guardrail_reason": "Validated Ollama FunctionGemma intent against read-only tool allowlist.",
            }

        tokens = re.findall(r"[A-Za-z0-9_]{2,15}", q)
        matched_genes = [tok.upper() for tok in tokens if tok.upper() in genes_upper]

        matched_cohort = next((c for c in known_cohorts if c.lower() in ql), None)
        if matched_cohort is None:
            if any(w in ql for w in ("synap", "neuron", "brain", "cortical", "psd")):
                matched_cohort = "cortical_excitatory_ltp_vs_resting"
            else:
                matched_cohort = known_cohorts[0] if known_cohorts else "kras_luad_tumor_vs_bystander"

        if any(w in ql for w in ("provenance", "daftar", "receipt", "hash", "audit log")):
            tool, args = "list_provenance", {"limit": 15}
        elif any(w in ql for w in ("release", "spillover", "bypass", "knockdown")):
            hub = matched_genes[0] if matched_genes else "KRAS"
            partner = matched_genes[1] if len(matched_genes) >= 2 else ("RAF1" if hub == "KRAS" else "CCNA2")
            tool, args = "steric_release", {"hub_gene": hub, "inhibited_partner": partner, "cohort_id": matched_cohort}
        elif any(w in ql for w in ("rewir", "drug", "derman", "kilid", "phospho", "pareto", "inhibit")):
            tool, args = "bridge_rewiring", {
                "cohort_id": matched_cohort,
                "drug_name": "sotorasib_plus_cdk2i" if "kras" in ql or "cdk2" in ql else "pathway_inhibitor",
                "focus_gene": matched_genes[0] if matched_genes else "KRAS",
            }
        elif any(w in ql for w in ("xor", "and", "steric", "compet", "hub", "ternary", "clash")):
            tool, args = "audit_hub", {"hub_gene": matched_genes[0] if matched_genes else "KRAS"}
        elif any(w in ql for w in ("cohort", "h5ad", "selectiv", "tumor", "bystander", "ground", "express")):
            tool, args = "ground_cohort", {"cohort_id": matched_cohort}
        else:
            tool, args = "list_dimers", {"gene": matched_genes[0] if matched_genes else None}

        return {
            "allowed": True,
            "tool": tool,
            "arguments": args,
            "backend": "deterministic_fallback",
            "guardrail_reason": "Validated against FunctionGemma read-only structural tool allowlist.",
        }


def render_markdown_report(overview: Dict[str, Any], dimers: Sequence[Dict[str, Any]], receipts: Sequence[Dict[str, Any]]) -> str:
    """Render a self-contained reproducible Markdown audit report with SHA-256 provenance."""
    lines = [
        "# shebeke (شبکه) v0.2.0 — Structural Interactome Audit Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Indexed Dimers:** {overview['total_dimers']}",
        f"- **daftar Hooked:** {overview['daftar_hooked']}",
        f"- **Tier Breakdown:** {json.dumps(overview['tier_counts'])}",
        "",
        "## Calibrated Dimer Summary",
        "",
        "| Complex ID | Edge | Source | pDockQ2_min | ipSAE min/max | LIS | Tier | Silent-Failure Flags |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for d in dimers:
        cal = d["calibration"]
        flags = ", ".join(cal["silent_failure_flags"]) or "clean"
        lines.append(
            f"| `{d['complex_id']}` | {d['chain_a_gene']}–{d['chain_b_gene']} | {d['dataset_source']} "
            f"| {d['pdockq2_min']:.3f} | {d['ipsae_min']:.3f} / {d['ipsae_max']:.3f} "
            f"| {d['lis_mean']:.3f} | `{cal['tier']}` | {flags} |"
        )
    lines.extend(["", "## Recent SHA-256 Provenance Receipts", ""])
    if receipts:
        lines.append("| Run ID | Action | Params SHA-256 | Result SHA-256 |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for r in receipts:
            lines.append(
                f"| `{r['run_id']}` | `{r['action']}` | `{r['params_sha256'][:16]}...` | `{r['result_sha256'][:16]}...` |"
            )
    else:
        lines.append("_No runtime receipts logged yet._")
    lines.append("")
    return "\n".join(lines)
