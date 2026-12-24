"""Paired Target vs. Healthy-Bystander single-cell co-expression & compartment grounding.

Mirrors the cellular context grounding layer in kilid and derman:
- Projects static 3D AlphaFold dimer priors onto paired Target (e.g., Tumor /
  Disease / Synaptic-Stimulated) vs. Healthy-Bystander single-cell expression
  cohorts (.h5ad via optional anndata, CSV/JSON tables, or built-in offline cohorts).
- Computes subcellular compartment co-localization overlap, calibrated active
  complex abundance proxy C_AB = sqrt(e_A * e_B) * coloc * cal_weight, and
  Complex Selectivity Index (CSI = log2((C_target + eps) / (C_healthy + eps))).
- Accounts for competitive hub stoichiometry reallocation across XOR partners.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .calibration import CalibrationTier
from .store import DimerRecord


@dataclass(frozen=True)
class CellularExpressionProfile:
    cohort_id: str
    target_label: str
    healthy_label: str
    target_expression: Dict[str, float]   # gene -> normalized log1p expression [0, ~5]
    healthy_expression: Dict[str, float]  # gene -> normalized log1p expression [0, ~5]
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroundedEdge:
    complex_id: str
    chain_a_gene: str
    chain_b_gene: str
    calibration_tier: str
    calibration_weight: float
    shared_compartments: List[str]
    colocalization_score: float
    target_expr_a: float
    target_expr_b: float
    healthy_expr_a: float
    healthy_expr_b: float
    target_complex_flux: float
    healthy_complex_flux: float
    selectivity_index_log2: float
    context_verdict: str  # "TARGET_ENRICHED" | "HOUSEKEEPING_SHARED" | "HEALTHY_ENRICHED" | "COMPARTMENT_MISMATCH" | "SILENT_UNEXPRESSED" | "STRUCTURAL_ABSTAIN"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def builtin_cohorts() -> Dict[str, CellularExpressionProfile]:
    """Curated offline paired Target vs. Healthy-Bystander expression cohorts."""
    return {
        "kras_luad_tumor_vs_bystander": CellularExpressionProfile(
            cohort_id="kras_luad_tumor_vs_bystander",
            target_label="LUAD_KRAS_G12C_Tumor",
            healthy_label="Alveolar_Healthy_Bystander",
            description="Paired lung adenocarcinoma KRAS-driven tumor vs. adjacent normal alveolar epithelium.",
            target_expression={
                "KRAS": 3.85, "RAF1": 3.20, "PIK3CA": 2.95, "RALGDS": 1.65,
                "EGFR": 3.60, "GRB2": 2.85, "CDK2": 3.45, "CCNA2": 3.70, "CKS1B": 3.30,
                "TP53": 1.15, "MDM2": 3.40, "PINK1": 1.10, "PRKN": 0.45,
                "DLG4": 0.05, "GRIN2B": 0.02, "SYNGAP1": 0.03,
                "HBA1": 0.10, "HBB": 0.10, "SARS2_MPRO": 0.00,
            },
            healthy_expression={
                "KRAS": 1.25, "RAF1": 1.35, "PIK3CA": 1.20, "RALGDS": 1.10,
                "EGFR": 1.10, "GRB2": 1.85, "CDK2": 0.65, "CCNA2": 0.30, "CKS1B": 0.55,
                "TP53": 2.40, "MDM2": 1.10, "PINK1": 2.10, "PRKN": 1.85,
                "DLG4": 0.04, "GRIN2B": 0.02, "SYNGAP1": 0.02,
                "HBA1": 0.20, "HBB": 0.20, "SARS2_MPRO": 0.00,
            },
        ),
        "cortical_excitatory_ltp_vs_resting": CellularExpressionProfile(
            cohort_id="cortical_excitatory_ltp_vs_resting",
            target_label="Cortical_Pyramidal_Active_Synapse",
            healthy_label="Glial_Bystander_Control",
            description="Neuroscience paired cohort: cortical L2/3 excitatory neurons vs. non-neuronal glial bystanders.",
            target_expression={
                "DLG4": 4.10, "GRIN2B": 3.65, "SYNGAP1": 3.55,
                "PINK1": 2.80, "PRKN": 2.65,
                "KRAS": 1.60, "RAF1": 1.45, "PIK3CA": 1.35, "RALGDS": 0.90,
                "EGFR": 0.35, "GRB2": 1.70, "CDK2": 0.25, "CCNA2": 0.08, "CKS1B": 0.20,
                "TP53": 1.20, "MDM2": 1.05, "HBA1": 0.05, "HBB": 0.05, "SARS2_MPRO": 0.00,
            },
            healthy_expression={
                "DLG4": 0.20, "GRIN2B": 0.08, "SYNGAP1": 0.12,
                "PINK1": 1.80, "PRKN": 1.30,
                "KRAS": 1.20, "RAF1": 1.15, "PIK3CA": 1.10, "RALGDS": 0.85,
                "EGFR": 1.25, "GRB2": 1.40, "CDK2": 0.45, "CCNA2": 0.15, "CKS1B": 0.35,
                "TP53": 1.50, "MDM2": 1.20, "HBA1": 0.05, "HBB": 0.05, "SARS2_MPRO": 0.00,
            },
        ),
    }


def load_expression_cohort(
    path: str | Path,
    target_group: str = "tumor",
    healthy_group: str = "healthy",
    group_col: str = "condition",
) -> CellularExpressionProfile:
    """Load a paired expression cohort from .h5ad (optional anndata), JSON, or CSV."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return CellularExpressionProfile(
            cohort_id=str(raw.get("cohort_id", p.stem)),
            target_label=str(raw.get("target_label", target_group)),
            healthy_label=str(raw.get("healthy_label", healthy_group)),
            target_expression={k.upper(): float(v) for k, v in raw["target_expression"].items()},
            healthy_expression={k.upper(): float(v) for k, v in raw["healthy_expression"].items()},
            description=str(raw.get("description", "")),
        )
    if suf in {".csv", ".tsv"}:
        delim = "\t" if suf == ".tsv" else ","
        tgt: Dict[str, float] = {}
        hlt: Dict[str, float] = {}
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter=delim):
                g = str(row["gene"]).strip().upper()
                tgt[g] = float(row.get("target_expression", row.get(target_group, 0.0)))
                hlt[g] = float(row.get("healthy_expression", row.get(healthy_group, 0.0)))
        return CellularExpressionProfile(
            cohort_id=p.stem,
            target_label=target_group,
            healthy_label=healthy_group,
            target_expression=tgt,
            healthy_expression=hlt,
            description=f"Loaded from {p.name}",
        )
    if suf == ".h5ad":
        try:
            import anndata as ad
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                "Reading .h5ad requires optional dependency `anndata` (`pip install shebeke-dimers[h5ad]`)"
            ) from exc
        adata = ad.read_h5ad(p)
        if group_col not in adata.obs.columns:
            raise ValueError(f"Column '{group_col}' not found in adata.obs")
        mask_t = (adata.obs[group_col].astype(str) == target_group).to_numpy()
        mask_h = (adata.obs[group_col].astype(str) == healthy_group).to_numpy()
        if not mask_t.any() or not mask_h.any():
            raise ValueError(f"Target '{target_group}' or healthy '{healthy_group}' has 0 cells in {group_col}")

        def _mean_vec(mask) -> Dict[str, float]:
            sub = adata.X[mask]
            vec = np.asarray(sub.mean(axis=0)).ravel()
            return {str(g).upper(): round(float(v), 4) for g, v in zip(adata.var_names, vec)}

        return CellularExpressionProfile(
            cohort_id=p.stem,
            target_label=target_group,
            healthy_label=healthy_group,
            target_expression=_mean_vec(mask_t),
            healthy_expression=_mean_vec(mask_h),
            description=f"Paired .h5ad cohort ({int(mask_t.sum())} target vs {int(mask_h.sum())} healthy cells)",
        )
    raise ValueError(f"Unsupported cohort format: {suf}")


def _colocalization(comp_a: Sequence[str], comp_b: Sequence[str]) -> Tuple[List[str], float]:
    sa = {c.strip().lower() for c in comp_a if c.strip()}
    sb = {c.strip().lower() for c in comp_b if c.strip()}
    if not sa or not sb:
        return [], 0.5
    shared = sorted(sa & sb)
    if not shared:
        return [], 0.0
    union = sa | sb
    # Smooth bonus when at least one compartment matches
    score = 0.5 + 0.5 * (len(shared) / len(union))
    return shared, round(score, 4)


def ground_interactome_paired(
    dimers: Sequence[DimerRecord],
    cohort: CellularExpressionProfile,
    min_expr_threshold: float = 0.25,
    eps: float = 0.05,
) -> List[GroundedEdge]:
    """Project calibrated 3D dimer priors onto paired Target vs Healthy cellular states."""
    results: List[GroundedEdge] = []
    for rec in dimers:
        cal = rec.calibrate()
        shared, coloc = _colocalization(rec.chain_a_compartments, rec.chain_b_compartments)
        ta = float(cohort.target_expression.get(rec.chain_a_gene, 0.0))
        tb = float(cohort.target_expression.get(rec.chain_b_gene, 0.0))
        ha = float(cohort.healthy_expression.get(rec.chain_a_gene, 0.0))
        hb = float(cohort.healthy_expression.get(rec.chain_b_gene, 0.0))

        t_flux = math.sqrt(max(0.0, ta * tb)) * coloc * cal.calibration_weight
        h_flux = math.sqrt(max(0.0, ha * hb)) * coloc * cal.calibration_weight
        csi = math.log2((t_flux + eps) / (h_flux + eps))

        if cal.tier == CalibrationTier.ABSTAIN_ARTIFACT:
            verdict = "STRUCTURAL_ABSTAIN"
        elif coloc == 0.0:
            verdict = "COMPARTMENT_MISMATCH"
        elif max(min(ta, tb), min(ha, hb)) < min_expr_threshold:
            verdict = "SILENT_UNEXPRESSED"
        elif csi >= 0.75:
            verdict = "TARGET_ENRICHED"
        elif csi <= -0.75:
            verdict = "HEALTHY_ENRICHED"
        else:
            verdict = "HOUSEKEEPING_SHARED"

        results.append(
            GroundedEdge(
                complex_id=rec.complex_id,
                chain_a_gene=rec.chain_a_gene,
                chain_b_gene=rec.chain_b_gene,
                calibration_tier=cal.tier.value,
                calibration_weight=cal.calibration_weight,
                shared_compartments=shared,
                colocalization_score=coloc,
                target_expr_a=round(ta, 3),
                target_expr_b=round(tb, 3),
                healthy_expr_a=round(ha, 3),
                healthy_expr_b=round(hb, 3),
                target_complex_flux=round(t_flux, 4),
                healthy_complex_flux=round(h_flux, 4),
                selectivity_index_log2=round(csi, 4),
                context_verdict=verdict,
            )
        )

    results.sort(key=lambda e: (e.context_verdict != "TARGET_ENRICHED", -e.selectivity_index_log2, -e.target_complex_flux))
    return results
