"""shebeke (شبکه): On-device AlphaFold proteome-scale dimer & interactome auditor."""

__version__ = "0.2.0.post1"

from .metrics import (
    InterfaceMetrics,
    compute_ipsae_directional,
    compute_lis,
    compute_pdockq2,
    score_dimer_matrices,
)
from .calibration import (
    CalibrationResult,
    CalibrationTier,
    calibrate_dimer,
)
from .cif import (
    ParsedChain,
    audit_structure_and_pae,
    downsample_pae_grid,
    parse_mmcif_chains,
    parse_pae_json,
    parse_pdb_chains,
)
from .store import DimerRecord, ShebekeStore, fetch_afdb_metadata
from .steric import (
    CompetitiveReleaseRow,
    HubCompetitionAudit,
    PhosphoInterfaceCollision,
    audit_hub_competition,
    detect_phosphosite_collisions,
    simulate_competitive_release,
)
from .context import (
    CellularExpressionProfile,
    GroundedEdge,
    ground_interactome_paired,
)
from .bridges import (
    FunctionGemmaRouter,
    KilidDermanBridge,
    ProvenanceLedger,
    render_markdown_report,
)
from .service import ShebekeService

__all__ = [
    "__version__",
    "InterfaceMetrics",
    "compute_ipsae_directional",
    "compute_lis",
    "compute_pdockq2",
    "score_dimer_matrices",
    "CalibrationResult",
    "CalibrationTier",
    "calibrate_dimer",
    "ParsedChain",
    "audit_structure_and_pae",
    "downsample_pae_grid",
    "parse_mmcif_chains",
    "parse_pae_json",
    "parse_pdb_chains",
    "DimerRecord",
    "ShebekeStore",
    "fetch_afdb_metadata",
    "CompetitiveReleaseRow",
    "HubCompetitionAudit",
    "PhosphoInterfaceCollision",
    "audit_hub_competition",
    "detect_phosphosite_collisions",
    "simulate_competitive_release",
    "CellularExpressionProfile",
    "GroundedEdge",
    "ground_interactome_paired",
    "FunctionGemmaRouter",
    "KilidDermanBridge",
    "ProvenanceLedger",
    "render_markdown_report",
    "ShebekeService",
]
