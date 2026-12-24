"""Pure-NumPy AlphaFold 2026 dimer interface scoring engine.

Implements:
- Directional ipSAE(A->B), ipSAE(B->A), ipSAE_min, ipSAE_max, and asymmetry delta
  (Dunbrack 2025/2026; AFDB 2026 quaternary-structure convention with 10 A PAE
  cutoff and optional 15 A spatial distance filter).
- Directional and minimum pDockQ2 (Zhu et al., Bioinformatics 2023) over 8 A
  inter-chain residue contacts.
- Local Interaction Score (LIS; Kim et al. 2024) over inter-chain PAE <= 12 A.
- Contact footprints on Chain A and Chain B for downstream hub steric auditing.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


# Zhu et al. (Bioinformatics 2023) fitted sigmoid parameters for pDockQ2
_PDOCKQ2_L = 1.31034849
_PDOCKQ2_X0 = 84.7336237
_PDOCKQ2_K = 0.0747393
_PDOCKQ2_B = 0.00501846
_PDOCKQ2_D0 = 10.0


@dataclass(frozen=True)
class InterfaceMetrics:
    ipsae_ab: float
    ipsae_ba: float
    ipsae_min: float
    ipsae_max: float
    ipsae_asymmetry: float
    pdockq2_ab: float
    pdockq2_ba: float
    pdockq2_min: float
    lis_ab: float
    lis_ba: float
    lis_mean: float
    iptm_proxy: float
    interface_plddt: float
    interface_pae: float
    n_contacts_8a: int
    n_valid_pae_pairs_ab: int
    n_valid_pae_pairs_ba: int
    chain_a_interface_residues: Tuple[int, ...]
    chain_b_interface_residues: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["chain_a_interface_residues"] = list(self.chain_a_interface_residues)
        d["chain_b_interface_residues"] = list(self.chain_b_interface_residues)
        return d


def _tm_d0(n_res: int) -> float:
    """TM-score length scale d0(n) with 1.0 A floor per Dunbrack ipSAE spec."""
    if n_res <= 15:
        return 1.0
    val = 1.24 * ((n_res - 15.0) ** (1.0 / 3.0)) - 1.8
    return float(max(1.0, val))


def _ipsae_one_direction(
    pae_block: np.ndarray,
    dist_block: Optional[np.ndarray] = None,
    pae_cutoff: float = 10.0,
    dist_cutoff: Optional[float] = 15.0,
) -> Tuple[float, int]:
    """Compute directional ipSAE(align_chain -> scored_chain)."""
    pae = np.asarray(pae_block, dtype=np.float64)
    if pae.ndim != 2 or pae.size == 0:
        return 0.0, 0

    mask = pae < pae_cutoff
    if dist_block is not None and dist_cutoff is not None:
        dist = np.asarray(dist_block, dtype=np.float64)
        if dist.shape != pae.shape:
            raise ValueError(f"dist_block shape {dist.shape} != pae_block shape {pae.shape}")
        mask = mask & (dist <= dist_cutoff)

    n_valid_total = int(mask.sum())
    if n_valid_total == 0:
        return 0.0, 0

    best = 0.0
    for i in range(pae.shape[0]):
        row_mask = mask[i]
        n_i = int(row_mask.sum())
        if n_i == 0:
            continue
        d0 = _tm_d0(n_i)
        vals = pae[i, row_mask]
        score = float(np.mean(1.0 / (1.0 + (vals / d0) ** 2)))
        if score > best:
            best = score
    return round(best, 4), n_valid_total


def compute_ipsae_directional(
    pae_ab: np.ndarray,
    pae_ba: np.ndarray,
    dist_ab: Optional[np.ndarray] = None,
    pae_cutoff: float = 10.0,
    dist_cutoff: Optional[float] = 15.0,
) -> Dict[str, Any]:
    """Compute both directions of ipSAE plus min, max, and asymmetry."""
    dist_ba = None if dist_ab is None else np.asarray(dist_ab, dtype=np.float64).T
    s_ab, n_ab = _ipsae_one_direction(pae_ab, dist_ab, pae_cutoff=pae_cutoff, dist_cutoff=dist_cutoff)
    s_ba, n_ba = _ipsae_one_direction(pae_ba, dist_ba, pae_cutoff=pae_cutoff, dist_cutoff=dist_cutoff)
    return {
        "ipsae_ab": s_ab,
        "ipsae_ba": s_ba,
        "ipsae_min": round(min(s_ab, s_ba), 4),
        "ipsae_max": round(max(s_ab, s_ba), 4),
        "ipsae_asymmetry": round(abs(s_ab - s_ba), 4),
        "n_valid_pae_pairs_ab": n_ab,
        "n_valid_pae_pairs_ba": n_ba,
    }


def compute_lis(
    pae_ab: np.ndarray,
    pae_ba: np.ndarray,
    pae_cutoff: float = 12.0,
) -> Dict[str, float]:
    """Compute Local Interaction Score (LIS) in both directions and their mean."""
    def _one(mat: np.ndarray) -> float:
        arr = np.asarray(mat, dtype=np.float64)
        valid = arr[arr <= pae_cutoff]
        if valid.size == 0:
            return 0.0
        return round(float(np.mean((pae_cutoff - valid) / pae_cutoff)), 4)

    ab = _one(pae_ab)
    ba = _one(pae_ba)
    return {"lis_ab": ab, "lis_ba": ba, "lis_mean": round(0.5 * (ab + ba), 4)}


def _pdockq2_sigmoid(mean_plddt: float, mean_ipae: float) -> float:
    x = mean_plddt / (1.0 + (mean_ipae / _PDOCKQ2_D0) ** 2)
    z = np.clip(-_PDOCKQ2_K * (x - _PDOCKQ2_X0), -60.0, 60.0)
    raw = _PDOCKQ2_L / (1.0 + float(np.exp(z))) + _PDOCKQ2_B
    return round(float(np.clip(raw, 0.0, 1.0)), 4)


def compute_pdockq2(
    dist_ab: np.ndarray,
    pae_ab: np.ndarray,
    pae_ba: np.ndarray,
    plddt_a: Sequence[float],
    plddt_b: Sequence[float],
    contact_cutoff: float = 8.0,
    residue_offset_a: int = 1,
    residue_offset_b: int = 1,
) -> Dict[str, Any]:
    """Compute directional and minimum pDockQ2 plus 1-indexed interface residue footprints."""
    dist = np.asarray(dist_ab, dtype=np.float64)
    p_ab = np.asarray(pae_ab, dtype=np.float64)
    p_ba = np.asarray(pae_ba, dtype=np.float64)
    qa = np.asarray(plddt_a, dtype=np.float64)
    qb = np.asarray(plddt_b, dtype=np.float64)

    if dist.shape != p_ab.shape or p_ba.shape != (dist.shape[1], dist.shape[0]):
        raise ValueError("Incompatible shapes across dist_ab, pae_ab, and pae_ba")
    if qa.shape[0] != dist.shape[0] or qb.shape[0] != dist.shape[1]:
        raise ValueError("pLDDT vector lengths must match chain lengths")

    # Normalize 0-1 pLDDT inputs to 0-100 if needed
    if qa.size and qa.max() <= 1.0 and qb.size and qb.max() <= 1.0:
        qa = qa * 100.0
        qb = qb * 100.0

    idx_a, idx_b = np.where(dist <= contact_cutoff)
    n_contacts = int(idx_a.size)
    if n_contacts == 0:
        return {
            "pdockq2_ab": 0.0,
            "pdockq2_ba": 0.0,
            "pdockq2_min": 0.0,
            "interface_plddt": 0.0,
            "interface_pae": 31.75,
            "n_contacts_8a": 0,
            "chain_a_interface_residues": (),
            "chain_b_interface_residues": (),
        }

    uniq_a = np.unique(idx_a)
    uniq_b = np.unique(idx_b)
    if_plddt = float(np.mean(np.concatenate([qa[uniq_a], qb[uniq_b]])))
    ipae_ab = float(np.mean(p_ab[idx_a, idx_b]))
    ipae_ba = float(np.mean(p_ba[idx_b, idx_a]))
    ipae_sym = 0.5 * (ipae_ab + ipae_ba)

    s_ab = _pdockq2_sigmoid(if_plddt, ipae_ab)
    s_ba = _pdockq2_sigmoid(if_plddt, ipae_ba)

    return {
        "pdockq2_ab": s_ab,
        "pdockq2_ba": s_ba,
        "pdockq2_min": round(min(s_ab, s_ba), 4),
        "interface_plddt": round(if_plddt, 2),
        "interface_pae": round(ipae_sym, 3),
        "n_contacts_8a": n_contacts,
        "chain_a_interface_residues": tuple(int(i + residue_offset_a) for i in uniq_a),
        "chain_b_interface_residues": tuple(int(j + residue_offset_b) for j in uniq_b),
    }


def _iptm_proxy_from_pae(pae_ab: np.ndarray, pae_ba: np.ndarray) -> float:
    """Whole-complex inter-chain TM proxy over all residue pairs (illustrates tail dilution)."""
    la, lb = pae_ab.shape
    d0 = _tm_d0(la + lb)
    ab_max = float(np.max(np.mean(1.0 / (1.0 + (pae_ab / d0) ** 2), axis=1)))
    ba_max = float(np.max(np.mean(1.0 / (1.0 + (pae_ba / d0) ** 2), axis=1)))
    return round(max(ab_max, ba_max), 4)


def score_dimer_matrices(
    pae_full: np.ndarray,
    len_a: int,
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    plddt_a: Sequence[float],
    plddt_b: Sequence[float],
    pae_cutoff: float = 10.0,
    ipsae_dist_cutoff: Optional[float] = 15.0,
    contact_cutoff: float = 8.0,
) -> InterfaceMetrics:
    """Score a full (L_A + L_B) x (L_A + L_B) PAE matrix and 3D chain coordinates."""
    pae = np.asarray(pae_full, dtype=np.float64)
    ca = np.asarray(coords_a, dtype=np.float64)
    cb = np.asarray(coords_b, dtype=np.float64)
    len_b = pae.shape[0] - len_a
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or len_b <= 0:
        raise ValueError("pae_full must be square with shape (len_a + len_b, len_a + len_b)")
    if ca.shape != (len_a, 3) or cb.shape != (len_b, 3):
        raise ValueError("coords_a and coords_b must have shapes (len_a, 3) and (len_b, 3)")

    pae_ab = pae[:len_a, len_a:]
    pae_ba = pae[len_a:, :len_a]
    diff = ca[:, None, :] - cb[None, :, :]
    dist_ab = np.sqrt(np.sum(diff * diff, axis=-1))

    ips = compute_ipsae_directional(
        pae_ab, pae_ba, dist_ab=dist_ab, pae_cutoff=pae_cutoff, dist_cutoff=ipsae_dist_cutoff
    )
    pdq = compute_pdockq2(
        dist_ab, pae_ab, pae_ba, plddt_a=plddt_a, plddt_b=plddt_b, contact_cutoff=contact_cutoff
    )
    lis = compute_lis(pae_ab, pae_ba)
    iptm = _iptm_proxy_from_pae(pae_ab, pae_ba)

    return InterfaceMetrics(
        ipsae_ab=ips["ipsae_ab"],
        ipsae_ba=ips["ipsae_ba"],
        ipsae_min=ips["ipsae_min"],
        ipsae_max=ips["ipsae_max"],
        ipsae_asymmetry=ips["ipsae_asymmetry"],
        pdockq2_ab=pdq["pdockq2_ab"],
        pdockq2_ba=pdq["pdockq2_ba"],
        pdockq2_min=pdq["pdockq2_min"],
        lis_ab=lis["lis_ab"],
        lis_ba=lis["lis_ba"],
        lis_mean=lis["lis_mean"],
        iptm_proxy=iptm,
        interface_plddt=pdq["interface_plddt"],
        interface_pae=pdq["interface_pae"],
        n_contacts_8a=pdq["n_contacts_8a"],
        n_valid_pae_pairs_ab=ips["n_valid_pae_pairs_ab"],
        n_valid_pae_pairs_ba=ips["n_valid_pae_pairs_ba"],
        chain_a_interface_residues=pdq["chain_a_interface_residues"],
        chain_b_interface_residues=pdq["chain_b_interface_residues"],
    )
