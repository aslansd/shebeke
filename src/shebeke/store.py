"""Embedded SQLite store for precomputed AlphaFold DB 2026 dimers & viral complexes.

Supports:
- Ingestion from CSV, TSV, JSONL, or Parquet (optional pyarrow) tables of
  AFDB 2026 homodimers, heterodimers, and VAD/viral complexes.
- Optional live metadata fetch against the post-June 2026 AFDB array schema
  (`https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}`).
- Curated, biologically grounded offline demo interactome (signalling hubs,
  synaptic scaffold complexes, hemoglobin reference, and planted silent-failure
  controls) so the workstation runs immediately offline on any laptop.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import csv
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.request

from .calibration import CalibrationResult, calibrate_dimer


@dataclass
class DimerRecord:
    complex_id: str
    chain_a_uniprot: str
    chain_a_gene: str
    chain_b_uniprot: str
    chain_b_gene: str
    complex_type: str  # "heterodimer" | "homodimer" | "viral_dimer"
    dataset_source: str  # e.g., "AFDB_2026_NVIDIA", "AFDB_2026_VAD", "AF3_LOCAL"
    pdockq2_min: float
    ipsae_min: float
    ipsae_max: float
    lis_mean: float
    iptm: float
    interface_plddt: float
    n_contacts_8a: int
    chain_a_interface_residues: List[int]
    chain_b_interface_residues: List[int]
    chain_a_compartments: List[str]
    chain_b_compartments: List[str]
    pathway: str = "general"
    chain_a_disorder_frac: float = 0.0
    chain_b_disorder_frac: float = 0.0
    notes: str = ""

    def calibrate(self) -> CalibrationResult:
        return calibrate_dimer(
            pdockq2_min=self.pdockq2_min,
            ipsae_min=self.ipsae_min,
            ipsae_max=self.ipsae_max,
            lis_mean=self.lis_mean,
            iptm=self.iptm,
            interface_plddt=self.interface_plddt,
            n_contacts_8a=self.n_contacts_8a,
            chain_a_disorder_frac=self.chain_a_disorder_frac,
            chain_b_disorder_frac=self.chain_b_disorder_frac,
        )

    def to_dict(self, include_calibration: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        if include_calibration:
            d["calibration"] = self.calibrate().to_dict()
        return d


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dimers (
    complex_id TEXT PRIMARY KEY,
    chain_a_uniprot TEXT NOT NULL,
    chain_a_gene TEXT NOT NULL,
    chain_b_uniprot TEXT NOT NULL,
    chain_b_gene TEXT NOT NULL,
    complex_type TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    pdockq2_min REAL NOT NULL,
    ipsae_min REAL NOT NULL,
    ipsae_max REAL NOT NULL,
    lis_mean REAL NOT NULL,
    iptm REAL NOT NULL,
    interface_plddt REAL NOT NULL,
    n_contacts_8a INTEGER NOT NULL,
    chain_a_interface_residues TEXT NOT NULL,
    chain_b_interface_residues TEXT NOT NULL,
    chain_a_compartments TEXT NOT NULL,
    chain_b_compartments TEXT NOT NULL,
    pathway TEXT NOT NULL DEFAULT 'general',
    chain_a_disorder_frac REAL NOT NULL DEFAULT 0.0,
    chain_b_disorder_frac REAL NOT NULL DEFAULT 0.0,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_dimers_gene_a ON dimers(chain_a_gene);
CREATE INDEX IF NOT EXISTS idx_dimers_gene_b ON dimers(chain_b_gene);
CREATE INDEX IF NOT EXISTS idx_dimers_pathway ON dimers(pathway);
"""


def _parse_int_list(val: Any) -> List[int]:
    if isinstance(val, list):
        return [int(x) for x in val]
    if val is None or val == "":
        return []
    s = str(val).strip()
    if s.startswith("["):
        return [int(x) for x in json.loads(s)]
    return [int(x.strip()) for x in s.replace(";", ",").split(",") if x.strip()]


def _parse_str_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if val is None or val == "":
        return []
    s = str(val).strip()
    if s.startswith("["):
        return [str(x).strip() for x in json.loads(s) if str(x).strip()]
    return [x.strip() for x in s.replace(";", ",").split(",") if x.strip()]


def curated_demo_dimers() -> List[DimerRecord]:
    """Curated offline benchmark interactome spanning AFDB 2026 dimers, synaptic hubs,
    oncogenic RAS/EGFR/CDK2 complexes, viral dimers, and planted silent-failure traps."""
    return [
        # 1. AFDB 2026 classic crystal-validated heterodimer: CDK2-CKS1B
        DimerRecord(
            complex_id="AF-0000000210768563",
            chain_a_uniprot="P24941", chain_a_gene="CDK2",
            chain_b_uniprot="P61024", chain_b_gene="CKS1B",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.712, ipsae_min=0.785, ipsae_max=0.814, lis_mean=0.691, iptm=0.83,
            interface_plddt=93.4, n_contacts_8a=54,
            chain_a_interface_residues=[205, 206, 208, 210, 211, 214, 215, 236, 238, 240, 242, 244, 246],
            chain_b_interface_residues=[35, 36, 38, 40, 41, 43, 45, 52, 54, 57, 60, 62],
            chain_a_compartments=["nucleus", "cytosol"],
            chain_b_compartments=["nucleus", "cytosol"],
            pathway="cell_cycle_signalling",
            notes="Crystal reference 1BUH; C-lobe CDK2 binding distinct from Cyclin A PSTAIRE interface.",
        ),
        # 2. CDK2-CCNA2 (AND-compatible with CKS1B on CDK2!)
        DimerRecord(
            complex_id="AF-0000000210769001",
            chain_a_uniprot="P24941", chain_a_gene="CDK2",
            chain_b_uniprot="P20248", chain_b_gene="CCNA2",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.764, ipsae_min=0.821, ipsae_max=0.846, lis_mean=0.734, iptm=0.86,
            interface_plddt=94.1, n_contacts_8a=72,
            chain_a_interface_residues=[42, 45, 46, 48, 49, 50, 52, 53, 56, 148, 150, 152, 155, 160],
            chain_b_interface_residues=[266, 267, 270, 271, 274, 295, 298, 302, 306, 310, 312],
            chain_a_compartments=["nucleus", "cytosol"],
            chain_b_compartments=["nucleus"],
            pathway="cell_cycle_signalling",
            notes="PSTAIRE helix + T-loop (Thr160 phosphorylation switch); non-overlapping with CKS1B -> ternary CDK2-CCNA2-CKS1B allowed.",
        ),
        # 3. KRAS-RAF1 (Switch I/II hub)
        DimerRecord(
            complex_id="AF-0000000211090101",
            chain_a_uniprot="P01116", chain_a_gene="KRAS",
            chain_b_uniprot="P04049", chain_b_gene="RAF1",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.684, ipsae_min=0.742, ipsae_max=0.779, lis_mean=0.665, iptm=0.79,
            interface_plddt=91.8, n_contacts_8a=48,
            chain_a_interface_residues=[31, 32, 33, 35, 36, 37, 38, 39, 40, 41, 61, 63, 64],
            chain_b_interface_residues=[64, 65, 66, 67, 68, 69, 70, 84, 86, 88, 89],
            chain_a_compartments=["plasma_membrane", "cytosol"],
            chain_b_compartments=["plasma_membrane", "cytosol"],
            pathway="mapk_ras_signalling",
            notes="Canonical Switch I effector interface (Tyr32/Thr35/Asp38); competes sterically with PIK3CA and RALGDS.",
        ),
        # 4. KRAS-PIK3CA (XOR-competing on KRAS Switch I!)
        DimerRecord(
            complex_id="AF-0000000211090102",
            chain_a_uniprot="P01116", chain_a_gene="KRAS",
            chain_b_uniprot="P42336", chain_b_gene="PIK3CA",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.531, ipsae_min=0.635, ipsae_max=0.688, lis_mean=0.544, iptm=0.66,
            interface_plddt=87.6, n_contacts_8a=39,
            chain_a_interface_residues=[32, 33, 35, 36, 37, 38, 39, 40, 62, 64, 67],
            chain_b_interface_residues=[225, 227, 228, 230, 231, 233, 235, 250, 252],
            chain_a_compartments=["plasma_membrane", "cytosol"],
            chain_b_compartments=["plasma_membrane", "cytosol"],
            pathway="mapk_ras_signalling",
            notes="PI3K-RBD shares KRAS Switch I footprint with RAF1 -> strictly XOR mutually exclusive.",
        ),
        # 5. KRAS-RALGDS (XOR-competing on KRAS Switch I!)
        DimerRecord(
            complex_id="AF-0000000211090103",
            chain_a_uniprot="P01116", chain_a_gene="KRAS",
            chain_b_uniprot="Q12967", chain_b_gene="RALGDS",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.589, ipsae_min=0.661, ipsae_max=0.712, lis_mean=0.582, iptm=0.71,
            interface_plddt=89.2, n_contacts_8a=42,
            chain_a_interface_residues=[31, 33, 35, 36, 37, 38, 39, 40, 41, 63],
            chain_b_interface_residues=[815, 817, 818, 820, 822, 824, 835, 837, 840],
            chain_a_compartments=["plasma_membrane", "cytosol"],
            chain_b_compartments=["plasma_membrane", "cytosol"],
            pathway="mapk_ras_signalling",
            notes="RalGDS RA domain competes on KRAS Switch I (XOR with RAF1 and PIK3CA).",
        ),
        # 6. KRAS-KRAS homodimer (alpha4-alpha5 dimerization interface -> AND-compatible with RAF1!)
        DimerRecord(
            complex_id="AF-0000000211090104",
            chain_a_uniprot="P01116", chain_a_gene="KRAS",
            chain_b_uniprot="P01116", chain_b_gene="KRAS",
            complex_type="homodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.412, ipsae_min=0.618, ipsae_max=0.629, lis_mean=0.491, iptm=0.64,
            interface_plddt=88.5, n_contacts_8a=31,
            chain_a_interface_residues=[135, 138, 139, 142, 145, 151, 154, 158, 161],
            chain_b_interface_residues=[135, 138, 139, 142, 145, 151, 154, 158, 161],
            chain_a_compartments=["plasma_membrane"],
            chain_b_compartments=["plasma_membrane"],
            pathway="mapk_ras_signalling",
            notes="Allosteric alpha4-alpha5 homodimerization interface; non-overlapping with Switch I effectors.",
        ),
        # 7. EGFR-GRB2 (Asymmetric SH2-phosphomotif rescue!)
        DimerRecord(
            complex_id="AF-0000000211120201",
            chain_a_uniprot="P00533", chain_a_gene="EGFR",
            chain_b_uniprot="P62993", chain_b_gene="GRB2",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.448, ipsae_min=0.421, ipsae_max=0.736, lis_mean=0.512, iptm=0.44,
            interface_plddt=84.3, n_contacts_8a=29,
            chain_a_interface_residues=[1066, 1067, 1068, 1069, 1070, 1071, 1091, 1092, 1093],
            chain_b_interface_residues=[86, 88, 90, 106, 108, 109, 111, 120, 121],
            chain_a_compartments=["plasma_membrane", "endosome"],
            chain_b_compartments=["plasma_membrane", "cytosol"],
            pathway="mapk_ras_signalling",
            chain_a_disorder_frac=0.22,
            notes="Asymmetric SLiM rescue: GRB2 SH2 docks cleanly onto EGFR C-tail pTyr1068/pTyr1092 motif (ipTM diluted by EGFR disordered tail).",
        ),
        # 8. TP53-MDM2 (Asymmetric peptide-in-cleft rescue!)
        DimerRecord(
            complex_id="AF-0000000211150301",
            chain_a_uniprot="P04637", chain_a_gene="TP53",
            chain_b_uniprot="Q00987", chain_b_gene="MDM2",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.518, ipsae_min=0.462, ipsae_max=0.794, lis_mean=0.596, iptm=0.41,
            interface_plddt=86.7, n_contacts_8a=34,
            chain_a_interface_residues=[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27],
            chain_b_interface_residues=[54, 58, 61, 62, 67, 72, 73, 93, 96, 99, 100],
            chain_a_compartments=["nucleus"],
            chain_b_compartments=["nucleus"],
            pathway="cell_cycle_signalling",
            chain_a_disorder_frac=0.38,
            notes="TP53 TAD1 amphipathic helix (Ser15/Thr18/Ser20 phosphorylation switches) in MDM2 cleft; classic ipTM tail-dilution rescue.",
        ),
        # 9. Synaptic scaffold hub: DLG4 (PSD-95) - GRIN2B (GluN2B C-tail PDZ1/2 motif)
        DimerRecord(
            complex_id="AF-0000000211200401",
            chain_a_uniprot="P78352", chain_a_gene="DLG4",
            chain_b_uniprot="Q13224", chain_b_gene="GRIN2B",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.472, ipsae_min=0.445, ipsae_max=0.761, lis_mean=0.538, iptm=0.39,
            interface_plddt=85.1, n_contacts_8a=27,
            chain_a_interface_residues=[170, 171, 172, 173, 174, 175, 176, 177, 225, 228, 229],
            chain_b_interface_residues=[1478, 1479, 1480, 1481, 1482, 1483, 1484],
            chain_a_compartments=["postsynaptic_density", "plasma_membrane"],
            chain_b_compartments=["postsynaptic_density", "plasma_membrane"],
            pathway="synaptic_signalling",
            chain_b_disorder_frac=0.34,
            notes="Neuroscience hub: PSD-95 PDZ2 binds GluN2B ESDV tail (Ser1480 CaMKII/CK2 phospho-switch disrupts binding).",
        ),
        # 10. Synaptic scaffold hub: DLG4 (PSD-95) - SYNGAP1 (PDZ3 interface -> AND-compatible with GRIN2B!)
        DimerRecord(
            complex_id="AF-0000000211200402",
            chain_a_uniprot="P78352", chain_a_gene="DLG4",
            chain_b_uniprot="Q96PV0", chain_b_gene="SYNGAP1",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.435, ipsae_min=0.418, ipsae_max=0.712, lis_mean=0.489, iptm=0.37,
            interface_plddt=83.8, n_contacts_8a=24,
            chain_a_interface_residues=[323, 324, 325, 326, 327, 328, 372, 375, 376],
            chain_b_interface_residues=[1336, 1337, 1338, 1339, 1340, 1341, 1342, 1343],
            chain_a_compartments=["postsynaptic_density", "plasma_membrane"],
            chain_b_compartments=["postsynaptic_density"],
            pathway="synaptic_signalling",
            chain_b_disorder_frac=0.41,
            notes="PSD-95 PDZ3 binds SynGAP1 QTRV motif; non-overlapping with PDZ2/GRIN2B -> simultaneous ternary synaptic assembly.",
        ),
        # 11. Hemoglobin HBA1-HBB (AFDB 2026 reference heterodimer)
        DimerRecord(
            complex_id="AF-0000000211046780",
            chain_a_uniprot="P69905", chain_a_gene="HBA1",
            chain_b_uniprot="P68871", chain_b_gene="HBB",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.814, ipsae_min=0.882, ipsae_max=0.896, lis_mean=0.812, iptm=0.91,
            interface_plddt=96.5, n_contacts_8a=68,
            chain_a_interface_residues=[31, 34, 35, 94, 95, 103, 107, 111, 114, 117, 118, 122],
            chain_b_interface_residues=[30, 33, 34, 99, 108, 112, 115, 116, 119, 123, 127],
            chain_a_compartments=["cytosol"],
            chain_b_compartments=["cytosol"],
            pathway="reference_standards",
            notes="Crystal reference 2HHB; gold-standard symmetric heterodimer.",
        ),
        # 12. Viral homodimer from AFDB 2026 VAD collection (SARS-CoV-2 Mpro)
        DimerRecord(
            complex_id="AF-VAD-SARS2-MPRO",
            chain_a_uniprot="P0DTD1_PRO5", chain_a_gene="SARS2_MPRO",
            chain_b_uniprot="P0DTD1_PRO5", chain_b_gene="SARS2_MPRO",
            complex_type="viral_dimer", dataset_source="AFDB_2026_VAD",
            pdockq2_min=0.778, ipsae_min=0.841, ipsae_max=0.849, lis_mean=0.764, iptm=0.88,
            interface_plddt=95.2, n_contacts_8a=76,
            chain_a_interface_residues=[1, 2, 4, 10, 11, 14, 123, 125, 139, 140, 166, 172, 290, 298],
            chain_b_interface_residues=[1, 2, 4, 10, 11, 14, 123, 125, 139, 140, 166, 172, 290, 298],
            chain_a_compartments=["viral_replication_organelle"],
            chain_b_compartments=["viral_replication_organelle"],
            pathway="viral_complexes",
            notes="AFDB 2026 VAD obligate catalytic viral homodimer (N-finger Ser1-Glu166).",
        ),
        # 13. Transient/borderline interaction: PINK1-PRKN
        DimerRecord(
            complex_id="AF-0000000211300501",
            chain_a_uniprot="Q9BXM7", chain_a_gene="PINK1",
            chain_b_uniprot="O60260", chain_b_gene="PRKN",
            complex_type="heterodimer", dataset_source="AFDB_2026_NVIDIA",
            pdockq2_min=0.205, ipsae_min=0.412, ipsae_max=0.534, lis_mean=0.382, iptm=0.48,
            interface_plddt=76.2, n_contacts_8a=19,
            chain_a_interface_residues=[362, 364, 384, 385, 402, 405, 408],
            chain_b_interface_residues=[61, 63, 64, 65, 66, 67, 68],
            chain_a_compartments=["mitochondria"],
            chain_b_compartments=["mitochondria", "cytosol"],
            pathway="mitophagy_signalling",
            notes="Transient kinase-substrate complex centered on PRKN_S65; directly links to kilid singleton rescue.",
        ),
        # 14. Planted silent failure #1: MONOMER_PLDDT_TRAP (high pLDDT monomers, wrong docking)
        DimerRecord(
            complex_id="AF-TRAP-PLDDT-001",
            chain_a_uniprot="P01116", chain_a_gene="KRAS",
            chain_b_uniprot="P68871", chain_b_gene="HBB",
            complex_type="heterodimer", dataset_source="AFDB_2026_AUDIT_CONTROL",
            pdockq2_min=0.094, ipsae_min=0.142, ipsae_max=0.188, lis_mean=0.115, iptm=0.31,
            interface_plddt=91.2, n_contacts_8a=14,
            chain_a_interface_residues=[101, 102, 105, 108],
            chain_b_interface_residues=[70, 72, 74, 77],
            chain_a_compartments=["plasma_membrane"],
            chain_b_compartments=["cytosol"],
            pathway="audit_controls",
            notes="Planted negative control: rigid monomers (pLDDT>90) docked nonspecifically with failed PAE/ipSAE.",
        ),
        # 15. Planted silent failure #2: DISORDERED_PACKING_ARTIFACT
        DimerRecord(
            complex_id="AF-TRAP-IDR-002",
            chain_a_uniprot="P04637", chain_a_gene="TP53",
            chain_b_uniprot="Q96PV0", chain_b_gene="SYNGAP1",
            complex_type="heterodimer", dataset_source="AFDB_2026_AUDIT_CONTROL",
            pdockq2_min=0.062, ipsae_min=0.095, ipsae_max=0.214, lis_mean=0.140, iptm=0.22,
            interface_plddt=54.8, n_contacts_8a=8,
            chain_a_interface_residues=[365, 368, 370, 372],
            chain_b_interface_residues=[1120, 1122, 1125],
            chain_a_compartments=["nucleus"],
            chain_b_compartments=["postsynaptic_density"],
            pathway="audit_controls",
            chain_a_disorder_frac=0.48,
            chain_b_disorder_frac=0.52,
            notes="Planted negative control: low-pLDDT disordered tails colliding across incompatible compartments.",
        ),
    ]


class ShebekeStore:
    """Embedded SQLite store for precomputed AlphaFold dimer datasets."""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert_many(self, records: Iterable[DimerRecord]) -> int:
        rows = [
            (
                r.complex_id,
                r.chain_a_uniprot,
                r.chain_a_gene.upper(),
                r.chain_b_uniprot,
                r.chain_b_gene.upper(),
                r.complex_type,
                r.dataset_source,
                float(r.pdockq2_min),
                float(r.ipsae_min),
                float(r.ipsae_max),
                float(r.lis_mean),
                float(r.iptm),
                float(r.interface_plddt),
                int(r.n_contacts_8a),
                json.dumps(r.chain_a_interface_residues),
                json.dumps(r.chain_b_interface_residues),
                json.dumps(r.chain_a_compartments),
                json.dumps(r.chain_b_compartments),
                r.pathway,
                float(r.chain_a_disorder_frac),
                float(r.chain_b_disorder_frac),
                r.notes,
            )
            for r in records
        ]
        self._conn.executemany(
            """
            INSERT INTO dimers (
                complex_id, chain_a_uniprot, chain_a_gene, chain_b_uniprot, chain_b_gene,
                complex_type, dataset_source, pdockq2_min, ipsae_min, ipsae_max, lis_mean,
                iptm, interface_plddt, n_contacts_8a, chain_a_interface_residues,
                chain_b_interface_residues, chain_a_compartments, chain_b_compartments,
                pathway, chain_a_disorder_frac, chain_b_disorder_frac, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(complex_id) DO UPDATE SET
                pdockq2_min=excluded.pdockq2_min,
                ipsae_min=excluded.ipsae_min,
                ipsae_max=excluded.ipsae_max,
                lis_mean=excluded.lis_mean,
                iptm=excluded.iptm,
                interface_plddt=excluded.interface_plddt,
                n_contacts_8a=excluded.n_contacts_8a,
                chain_a_interface_residues=excluded.chain_a_interface_residues,
                chain_b_interface_residues=excluded.chain_b_interface_residues,
                chain_a_compartments=excluded.chain_a_compartments,
                chain_b_compartments=excluded.chain_b_compartments,
                pathway=excluded.pathway,
                chain_a_disorder_frac=excluded.chain_a_disorder_frac,
                chain_b_disorder_frac=excluded.chain_b_disorder_frac,
                notes=excluded.notes
            """,
            rows,
        )
        self._conn.commit()
        return len(rows)

    def seed_demo(self) -> int:
        return self.upsert_many(curated_demo_dimers())

    def _row_to_record(self, row: sqlite3.Row) -> DimerRecord:
        return DimerRecord(
            complex_id=row["complex_id"],
            chain_a_uniprot=row["chain_a_uniprot"],
            chain_a_gene=row["chain_a_gene"],
            chain_b_uniprot=row["chain_b_uniprot"],
            chain_b_gene=row["chain_b_gene"],
            complex_type=row["complex_type"],
            dataset_source=row["dataset_source"],
            pdockq2_min=row["pdockq2_min"],
            ipsae_min=row["ipsae_min"],
            ipsae_max=row["ipsae_max"],
            lis_mean=row["lis_mean"],
            iptm=row["iptm"],
            interface_plddt=row["interface_plddt"],
            n_contacts_8a=row["n_contacts_8a"],
            chain_a_interface_residues=json.loads(row["chain_a_interface_residues"]),
            chain_b_interface_residues=json.loads(row["chain_b_interface_residues"]),
            chain_a_compartments=json.loads(row["chain_a_compartments"]),
            chain_b_compartments=json.loads(row["chain_b_compartments"]),
            pathway=row["pathway"],
            chain_a_disorder_frac=row["chain_a_disorder_frac"],
            chain_b_disorder_frac=row["chain_b_disorder_frac"],
            notes=row["notes"],
        )

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM dimers")
        return int(cur.fetchone()[0])

    def get(self, complex_id: str) -> Optional[DimerRecord]:
        cur = self._conn.execute("SELECT * FROM dimers WHERE complex_id = ?", (complex_id,))
        row = cur.fetchone()
        return self._row_to_record(row) if row else None

    def list_dimers(
        self,
        gene: Optional[str] = None,
        pathway: Optional[str] = None,
        complex_type: Optional[str] = None,
        limit: int = 500,
    ) -> List[DimerRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if gene:
            g = gene.upper()
            clauses.append("(chain_a_gene = ? OR chain_b_gene = ?)")
            params.extend([g, g])
        if pathway and pathway != "all":
            clauses.append("pathway = ?")
            params.append(pathway)
        if complex_type and complex_type != "all":
            clauses.append("complex_type = ?")
            params.append(complex_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM dimers {where} ORDER BY ipsae_max DESC LIMIT ?"
        params.append(int(limit))
        cur = self._conn.execute(sql, params)
        return [self._row_to_record(r) for r in cur.fetchall()]

    def list_hubs(self) -> List[Dict[str, Any]]:
        dimers = self.list_dimers(limit=5000)
        deg: Dict[str, int] = {}
        for d in dimers:
            deg[d.chain_a_gene] = deg.get(d.chain_a_gene, 0) + 1
            if d.chain_b_gene != d.chain_a_gene:
                deg[d.chain_b_gene] = deg.get(d.chain_b_gene, 0) + 1
        return [
            {"gene": g, "degree": c}
            for g, c in sorted(deg.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    def ingest_file(self, path: str | Path) -> int:
        """Ingest precomputed AFDB 2026 dimer records from CSV, TSV, JSONL, or Parquet."""
        p = Path(path)
        suffix = p.suffix.lower()
        rows: List[Dict[str, Any]] = []
        if suffix in {".csv", ".tsv"}:
            delim = "\t" if suffix == ".tsv" else ","
            with p.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter=delim))
        elif suffix in {".jsonl", ".ndjson"}:
            with p.open("r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        elif suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("dimers", [])
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError("Install optional dependency `pyarrow` (`pip install shebeke-dimers[parquet]`)") from exc
            rows = pq.read_table(p).to_pylist()
        else:
            raise ValueError(f"Unsupported dimer table format: {suffix}")

        records: List[DimerRecord] = []
        for row in rows:
            records.append(
                DimerRecord(
                    complex_id=str(row["complex_id"]),
                    chain_a_uniprot=str(row.get("chain_a_uniprot", "")),
                    chain_a_gene=str(row["chain_a_gene"]).upper(),
                    chain_b_uniprot=str(row.get("chain_b_uniprot", "")),
                    chain_b_gene=str(row["chain_b_gene"]).upper(),
                    complex_type=str(row.get("complex_type", "heterodimer")),
                    dataset_source=str(row.get("dataset_source", "LOCAL_INGEST")),
                    pdockq2_min=float(row["pdockq2_min"]),
                    ipsae_min=float(row["ipsae_min"]),
                    ipsae_max=float(row.get("ipsae_max", row["ipsae_min"])),
                    lis_mean=float(row.get("lis_mean", 0.0)),
                    iptm=float(row.get("iptm", 0.0)),
                    interface_plddt=float(row.get("interface_plddt", 80.0)),
                    n_contacts_8a=int(float(row.get("n_contacts_8a", 20))),
                    chain_a_interface_residues=_parse_int_list(row.get("chain_a_interface_residues", [])),
                    chain_b_interface_residues=_parse_int_list(row.get("chain_b_interface_residues", [])),
                    chain_a_compartments=_parse_str_list(row.get("chain_a_compartments", ["cytosol"])),
                    chain_b_compartments=_parse_str_list(row.get("chain_b_compartments", ["cytosol"])),
                    pathway=str(row.get("pathway", "ingested")),
                    chain_a_disorder_frac=float(row.get("chain_a_disorder_frac", 0.0)),
                    chain_b_disorder_frac=float(row.get("chain_b_disorder_frac", 0.0)),
                    notes=str(row.get("notes", "")),
                )
            )
        return self.upsert_many(records)


def fetch_afdb_metadata(uniprot_id: str, timeout: float = 10.0) -> List[Dict[str, Any]]:
    """Optional online fetch against the post-June 2026 EMBL-EBI AlphaFold DB predictions array API."""
    url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id.strip()}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "shebeke-dimers/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if isinstance(payload, list):
        return payload
    return [payload]
