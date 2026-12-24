"""Pure-Python mmCIF / PDB + AlphaFold PAE JSON parser (zero C dependencies).

Parses real AlphaFold DB 2026 dimer `.cif`, AlphaFold Server (AF3) `.cif`, or
ColabFold `.pdb` structures alongside AFDB / AF3 / ColabFold PAE `.json` files:
- Extracts per-chain residue indices, C-beta coordinates (C-alpha fallback for
  Glycine, matching Dunbrack ipSAE and Zhu pDockQ2 conventions), and per-residue
  pLDDT from B-factors.
- Supports all common PAE JSON schemas:
    1. AFDB list format: `[{"predicted_aligned_error": [[...]]}]`
    2. AF3 / AlphaFold Server full_data format: `{"pae": [[...]]}`
    3. ColabFold dict format: `{"predicted_aligned_error": [[...]]}`
- Downsamples the full PAE matrix into a compact grid for 0-CDN SVG heatmap
  rendering in the localhost workbench.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import shlex
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .calibration import CalibrationResult, calibrate_dimer
from .metrics import InterfaceMetrics, score_dimer_matrices


@dataclass(frozen=True)
class ParsedChain:
    chain_id: str
    residue_numbers: Tuple[int, ...]
    residue_names: Tuple[str, ...]
    coords: np.ndarray  # shape (L, 3), CB (or CA for GLY / fallback)
    plddt: np.ndarray   # shape (L,), 0-100 scale


def _tokenize_cif_line(line: str) -> List[str]:
    # Fast tokenizer handling single/double quoted mmCIF tokens
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def parse_mmcif_chains(text: str) -> Dict[str, ParsedChain]:
    """Extract polymer chains (CB/CA coords + B-factor pLDDT) from mmCIF text."""
    lines = text.splitlines()
    n = len(lines)
    i = 0

    # residue_map[chain_id][res_seq] = {"resname": str, "CA": (x,y,z,b), "CB": (x,y,z,b)}
    residue_map: Dict[str, Dict[int, Dict[str, Any]]] = {}
    chain_order: List[str] = []

    while i < n:
        stripped = lines[i].strip()
        if stripped == "loop_":
            i += 1
            cols: List[str] = []
            while i < n and lines[i].strip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                col_idx = {c: idx for idx, c in enumerate(cols)}
                idx_group = col_idx.get("_atom_site.group_PDB")
                idx_atom = col_idx.get("_atom_site.label_atom_id") or col_idx.get("_atom_site.auth_atom_id")
                idx_comp = col_idx.get("_atom_site.label_comp_id") or col_idx.get("_atom_site.auth_comp_id")
                idx_chain = col_idx.get("_atom_site.auth_asym_id") or col_idx.get("_atom_site.label_asym_id")
                idx_seq = col_idx.get("_atom_site.auth_seq_id") or col_idx.get("_atom_site.label_seq_id")
                idx_x = col_idx.get("_atom_site.Cartn_x")
                idx_y = col_idx.get("_atom_site.Cartn_y")
                idx_z = col_idx.get("_atom_site.Cartn_z")
                idx_b = col_idx.get("_atom_site.B_iso_or_equiv")
                idx_model = col_idx.get("_atom_site.pdbx_PDB_model_num")

                if None in (idx_atom, idx_chain, idx_seq, idx_x, idx_y, idx_z):
                    continue

                first_model: Optional[str] = None
                while i < n:
                    row_line = lines[i].strip()
                    if not row_line or row_line.startswith("#") or row_line.startswith("loop_") or row_line.startswith("_"):
                        break
                    toks = _tokenize_cif_line(row_line)
                    i += 1
                    if len(toks) < len(cols):
                        continue
                    if idx_model is not None:
                        m = toks[idx_model]
                        if first_model is None:
                            first_model = m
                        elif m != first_model:
                            continue
                    if idx_group is not None and toks[idx_group] != "ATOM":
                        continue
                    atom_name = toks[idx_atom]
                    if atom_name not in ("CA", "CB"):
                        continue
                    chain = toks[idx_chain]
                    try:
                        res_seq = int(toks[idx_seq])
                        x, y, z = float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z])
                        bfac = float(toks[idx_b]) if idx_b is not None and toks[idx_b] not in (".", "?") else 80.0
                    except ValueError:
                        continue
                    if chain not in residue_map:
                        residue_map[chain] = {}
                        chain_order.append(chain)
                    entry = residue_map[chain].setdefault(
                        res_seq, {"resname": toks[idx_comp] if idx_comp is not None else "UNK"}
                    )
                    entry[atom_name] = (x, y, z, bfac)
                continue
        i += 1

    return _finalize_chains(residue_map, chain_order)


def parse_pdb_chains(text: str) -> Dict[str, ParsedChain]:
    """Extract polymer chains (CB/CA coords + B-factor pLDDT) from PDB text."""
    residue_map: Dict[str, Dict[int, Dict[str, Any]]] = {}
    chain_order: List[str] = []

    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ("CA", "CB"):
            continue
        resname = line[17:20].strip() or "UNK"
        chain = (line[21:22].strip() or "A")
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            bfac = float(line[60:66].strip()) if len(line) >= 66 and line[60:66].strip() else 80.0
        except ValueError:
            continue
        if chain not in residue_map:
            residue_map[chain] = {}
            chain_order.append(chain)
        entry = residue_map[chain].setdefault(res_seq, {"resname": resname})
        entry[atom_name] = (x, y, z, bfac)

    return _finalize_chains(residue_map, chain_order)


def _finalize_chains(
    residue_map: Dict[str, Dict[int, Dict[str, Any]]],
    chain_order: Sequence[str],
) -> Dict[str, ParsedChain]:
    chains: Dict[str, ParsedChain] = {}
    for cid in chain_order:
        res_dict = residue_map[cid]
        res_nums: List[int] = []
        res_names: List[str] = []
        coords: List[Tuple[float, float, float]] = []
        plddts: List[float] = []
        for rnum in sorted(res_dict.keys()):
            ent = res_dict[rnum]
            resname = ent["resname"]
            # Use CB when present (non-GLY), else fall back to CA
            atom = ent.get("CB") if (resname != "GLY" and "CB" in ent) else ent.get("CA") or ent.get("CB")
            if atom is None:
                continue
            res_nums.append(rnum)
            res_names.append(resname)
            coords.append((atom[0], atom[1], atom[2]))
            plddts.append(atom[3])
        if res_nums:
            arr_p = np.asarray(plddts, dtype=np.float64)
            if arr_p.max() <= 1.0:
                arr_p = arr_p * 100.0
            chains[cid] = ParsedChain(
                chain_id=cid,
                residue_numbers=tuple(res_nums),
                residue_names=tuple(res_names),
                coords=np.asarray(coords, dtype=np.float64),
                plddt=arr_p,
            )
    return chains


def parse_structure_text(text: str, filename: str = "model.cif") -> Dict[str, ParsedChain]:
    """Auto-detect mmCIF vs PDB from content or extension and parse chains."""
    lower = filename.lower()
    if lower.endswith(".pdb") or ("_atom_site." not in text and "ATOM  " in text):
        return parse_pdb_chains(text)
    return parse_mmcif_chains(text)


def parse_pae_json(payload: Any) -> np.ndarray:
    """Extract 2D (N, N) PAE matrix from AFDB, AF3, or ColabFold JSON payload."""
    if isinstance(payload, (str, bytes)):
        payload = json.loads(payload)
    if isinstance(payload, list):
        if not payload:
            raise ValueError("Empty PAE JSON list")
        if isinstance(payload[0], dict):
            payload = payload[0]
        elif isinstance(payload[0], list):
            mat = np.asarray(payload, dtype=np.float64)
            if mat.ndim == 2 and mat.shape[0] == mat.shape[1]:
                return mat
    if isinstance(payload, dict):
        for key in ("predicted_aligned_error", "pae", "pae_matrix"):
            if key in payload:
                mat = np.asarray(payload[key], dtype=np.float64)
                if mat.ndim == 2 and mat.shape[0] == mat.shape[1]:
                    return mat
    raise ValueError(
        "Unrecognized PAE JSON schema. Expected AFDB `[{predicted_aligned_error: ...}]`, "
        "AF3 `{pae: ...}`, or a square 2D numeric matrix."
    )


def downsample_pae_grid(pae_full: np.ndarray, max_bins: int = 40) -> Dict[str, Any]:
    """Downsample an (N, N) PAE matrix into a compact grid for 0-CDN SVG heatmap rendering."""
    pae = np.asarray(pae_full, dtype=np.float64)
    n = pae.shape[0]
    bins = min(max_bins, n)
    edges = np.linspace(0, n, bins + 1, dtype=int)
    grid: List[List[float]] = []
    for r in range(bins):
        row_vals: List[float] = []
        r0, r1 = int(edges[r]), max(int(edges[r + 1]), int(edges[r]) + 1)
        for c in range(bins):
            c0, c1 = int(edges[c]), max(int(edges[c + 1]), int(edges[c]) + 1)
            row_vals.append(round(float(np.mean(pae[r0:r1, c0:c1])), 2))
        grid.append(row_vals)
    return {"size": bins, "original_n": n, "values": grid}


def audit_structure_and_pae(
    structure_text: str,
    pae_json_text: str,
    filename: str = "model.cif",
    chain_a_id: Optional[str] = None,
    chain_b_id: Optional[str] = None,
    pae_cutoff: float = 10.0,
    ipsae_dist_cutoff: Optional[float] = 15.0,
) -> Dict[str, Any]:
    """Parse a dimer mmCIF/PDB + PAE JSON, compute exact ipSAE/pDockQ2/LIS, and calibrate."""
    chains = parse_structure_text(structure_text, filename=filename)
    if len(chains) < 2:
        raise ValueError(f"Expected at least 2 polymer chains in {filename}, found {len(chains)} ({list(chains)})")

    chain_ids = list(chains.keys())
    ca_id = chain_a_id or chain_ids[0]
    cb_id = chain_b_id or chain_ids[1]
    if ca_id not in chains or cb_id not in chains or ca_id == cb_id:
        raise ValueError(f"Invalid chain pair ({ca_id}, {cb_id}); available chains: {chain_ids}")

    ca = chains[ca_id]
    cb = chains[cb_id]
    pae_full = parse_pae_json(pae_json_text)

    # Slice the relevant chain blocks from the full PAE matrix using chain order offsets
    offsets: Dict[str, Tuple[int, int]] = {}
    cursor = 0
    for cid in chain_ids:
        length = len(chains[cid].residue_numbers)
        offsets[cid] = (cursor, cursor + length)
        cursor += length

    if pae_full.shape[0] < cursor:
        # Fallback if PAE matches strictly (len_a + len_b)
        if pae_full.shape[0] == len(ca.residue_numbers) + len(cb.residue_numbers):
            pae_sub = pae_full
        else:
            raise ValueError(
                f"PAE matrix size {pae_full.shape[0]} does not match structure residues ({cursor} total; "
                f"{len(ca.residue_numbers)}+{len(cb.residue_numbers)} for {ca_id}+{cb_id})."
            )
    else:
        a0, a1 = offsets[ca_id]
        b0, b1 = offsets[cb_id]
        idx = list(range(a0, a1)) + list(range(b0, b1))
        pae_sub = pae_full[np.ix_(idx, idx)]

    len_a = len(ca.residue_numbers)
    metrics = score_dimer_matrices(
        pae_full=pae_sub,
        len_a=len_a,
        coords_a=ca.coords,
        coords_b=cb.coords,
        plddt_a=ca.plddt,
        plddt_b=cb.plddt,
        pae_cutoff=pae_cutoff,
        ipsae_dist_cutoff=ipsae_dist_cutoff,
    )

    # Map 1-based positional indices back to true structure residue numbers
    mapped_a = [int(ca.residue_numbers[i - 1]) for i in metrics.chain_a_interface_residues if 1 <= i <= len_a]
    mapped_b = [int(cb.residue_numbers[j - 1]) for j in metrics.chain_b_interface_residues if 1 <= j <= len(cb.residue_numbers)]

    disorder_a = float(np.mean(ca.plddt < 70.0))
    disorder_b = float(np.mean(cb.plddt < 70.0))

    cal = calibrate_dimer(
        pdockq2_min=metrics.pdockq2_min,
        ipsae_min=metrics.ipsae_min,
        ipsae_max=metrics.ipsae_max,
        lis_mean=metrics.lis_mean,
        iptm=metrics.iptm_proxy,
        interface_plddt=metrics.interface_plddt,
        n_contacts_8a=metrics.n_contacts_8a,
        chain_a_disorder_frac=disorder_a,
        chain_b_disorder_frac=disorder_b,
    )

    m_dict = metrics.to_dict()
    m_dict["chain_a_interface_residues"] = mapped_a
    m_dict["chain_b_interface_residues"] = mapped_b

    return {
        "filename": filename,
        "chain_a_id": ca_id,
        "chain_b_id": cb_id,
        "len_a": len_a,
        "len_b": len(cb.residue_numbers),
        "chain_a_disorder_frac": round(disorder_a, 4),
        "chain_b_disorder_frac": round(disorder_b, 4),
        "metrics": m_dict,
        "calibration": cal.to_dict(),
        "pae_heatmap": downsample_pae_grid(pae_sub, max_bins=36),
        "chain_a_fraction": round(len_a / float(pae_sub.shape[0]), 4),
    }
