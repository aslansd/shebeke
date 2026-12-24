"""2D+D Joint Interface Calibration & Silent-Failure Auditing for AlphaFold Dimers.

Calibrates (pDockQ2_min, ipSAE_min, ipSAE_max, LIS, ΔipSAE) against AFDB 2026
quaternary-structure thresholds (pDockQ2 >= 0.23, ipSAE >= 0.60) while explicitly
rescuing genuine asymmetric peptide/SLiM interfaces and abstaining on documented
AlphaFold-Multimer / ColabFold silent-failure traps.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class CalibrationTier(str, Enum):
    CONFIDENT_COMPLEX = "CONFIDENT_COMPLEX"
    ASYMMETRIC_MOTIF_RESCUE = "ASYMMETRIC_MOTIF_RESCUE"
    TRANSIENT_OR_FLEXIBLE = "TRANSIENT_OR_FLEXIBLE"
    ABSTAIN_ARTIFACT = "ABSTAIN_ARTIFACT"


@dataclass(frozen=True)
class CalibrationResult:
    tier: CalibrationTier
    calibration_weight: float
    passes_afdb_2026_gate: bool
    silent_failure_flags: List[str]
    rationale: str
    metrics_snapshot: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tier"] = self.tier.value
        return d


def calibrate_dimer(
    pdockq2_min: float,
    ipsae_min: float,
    ipsae_max: float,
    lis_mean: float,
    iptm: float = 0.0,
    interface_plddt: float = 80.0,
    n_contacts_8a: int = 25,
    chain_a_disorder_frac: float = 0.0,
    chain_b_disorder_frac: float = 0.0,
    pdockq2_cut: float = 0.23,
    ipsae_cut: float = 0.60,
    lis_cut: float = 0.35,
) -> CalibrationResult:
    """Classify a predicted dimer into a calibrated reliability tier with failure flags.

    Silent-failure traps explicitly audited:
    1. MONOMER_PLDDT_TRAP: high monomer/interface pLDDT (>= 85) with failed inter-chain PAE
       (ipSAE_max < 0.45 or pDockQ2_min < 0.23) — rigid folds docked nonspecifically.
    2. IPTM_TAIL_DILUTION: ipTM dragged below 0.50 by disordered tails despite high
       ipSAE_max (>= 0.65) and pDockQ2_min (>= 0.23).
    3. DIRECTIONAL_PAE_ASYMMETRY: |ipSAE_max - ipSAE_min| >= 0.20 (Dunbrack 2026);
       indicative of asymmetric peptide/SLiM docking or one disordered partner.
    4. DISORDERED_PACKING_ARTIFACT: low interface pLDDT (< 65) or sparse contacts (< 10)
       masquerading as an interface.
    5. SINGLE_METRIC_DISCORDANCE: pDockQ2 passes while ipSAE fails (or vice versa),
       warning against single-threshold acceptance.
    """
    asymmetry = round(max(0.0, ipsae_max - ipsae_min), 4)
    flags: List[str] = []

    if interface_plddt >= 85.0 and (ipsae_max < 0.45 or pdockq2_min < pdockq2_cut):
        flags.append("MONOMER_PLDDT_TRAP")

    if iptm > 0.0 and iptm < 0.50 and ipsae_max >= 0.65 and pdockq2_min >= pdockq2_cut:
        flags.append("IPTM_TAIL_DILUTION")

    if asymmetry >= 0.20:
        flags.append("DIRECTIONAL_PAE_ASYMMETRY")

    if interface_plddt < 65.0 or (n_contacts_8a < 10 and pdockq2_min < pdockq2_cut):
        flags.append("DISORDERED_PACKING_ARTIFACT")

    if (pdockq2_min >= pdockq2_cut) != (ipsae_max >= ipsae_cut):
        flags.append("SINGLE_METRIC_DISCORDANCE")

    if max(chain_a_disorder_frac, chain_b_disorder_frac) >= 0.45 and interface_plddt < 70.0:
        flags.append("HIGH_IDR_EXPOSURE")

    passes_afdb = (pdockq2_min >= pdockq2_cut) and (ipsae_max >= ipsae_cut)

    # Decision surface
    if (
        pdockq2_min >= pdockq2_cut
        and ipsae_min >= ipsae_cut
        and lis_mean >= lis_cut
        and interface_plddt >= 65.0
    ):
        tier = CalibrationTier.CONFIDENT_COMPLEX
        # Smooth reliability weight in [0.75, 1.00]
        weight = min(1.0, 0.70 + 0.15 * min(1.0, ipsae_min / 0.85) + 0.15 * min(1.0, pdockq2_min / 0.70))
        rationale = (
            f"Passes joint AFDB 2026 gate in both directions (pDockQ2_min={pdockq2_min:.3f} >= {pdockq2_cut}, "
            f"ipSAE_min={ipsae_min:.3f} >= {ipsae_cut}, LIS={lis_mean:.3f})."
        )
    elif (
        pdockq2_min >= pdockq2_cut
        and ipsae_max >= max(ipsae_cut, 0.65)
        and lis_mean >= 0.30
        and interface_plddt >= 65.0
        and asymmetry >= 0.15
    ):
        tier = CalibrationTier.ASYMMETRIC_MOTIF_RESCUE
        weight = min(0.85, 0.55 + 0.20 * min(1.0, ipsae_max / 0.85) + 0.10 * min(1.0, pdockq2_min / 0.60))
        rationale = (
            f"Rescued asymmetric interface (SLiM/motif or receptor-peptide complex): "
            f"ipSAE_max={ipsae_max:.3f} and pDockQ2_min={pdockq2_min:.3f} pass despite "
            f"directional asymmetry ΔipSAE={asymmetry:.3f} (ipSAE_min={ipsae_min:.3f})."
        )
    elif (
        (ipsae_max >= 0.45 and lis_mean >= 0.30 and interface_plddt >= 62.0)
        or (pdockq2_min >= 0.18 and ipsae_max >= 0.50 and interface_plddt >= 65.0)
    ):
        tier = CalibrationTier.TRANSIENT_OR_FLEXIBLE
        weight = min(0.55, 0.25 + 0.20 * min(1.0, ipsae_max / 0.70) + 0.10 * min(1.0, lis_mean / 0.50))
        rationale = (
            f"Borderline/transient contact geometry (pDockQ2_min={pdockq2_min:.3f}, "
            f"ipSAE_max={ipsae_max:.3f}, LIS={lis_mean:.3f}); treat as hypothesis requiring "
            f"contextual co-expression or mutational verification."
        )
    else:
        tier = CalibrationTier.ABSTAIN_ARTIFACT
        weight = 0.0
        rationale = (
            f"Abstained: fails joint structural reliability (pDockQ2_min={pdockq2_min:.3f}, "
            f"ipSAE_max={ipsae_max:.3f}, LIS={lis_mean:.3f}, if-pLDDT={interface_plddt:.1f}). "
            f"Flags: {', '.join(flags) if flags else 'LOW_INTERFACE_CONFIDENCE'}."
        )

    return CalibrationResult(
        tier=tier,
        calibration_weight=round(weight, 4),
        passes_afdb_2026_gate=passes_afdb,
        silent_failure_flags=flags,
        rationale=rationale,
        metrics_snapshot={
            "pdockq2_min": round(pdockq2_min, 4),
            "ipsae_min": round(ipsae_min, 4),
            "ipsae_max": round(ipsae_max, 4),
            "ipsae_asymmetry": asymmetry,
            "lis_mean": round(lis_mean, 4),
            "iptm": round(iptm, 4),
            "interface_plddt": round(interface_plddt, 2),
        },
    )
