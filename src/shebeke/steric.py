"""Hub steric-competition (XOR vs AND) & kilid phosphosite-interface switch auditor.

Detects two structural failure modes invisible to 2D PPI graphs:
1. Steric exclusion on hub proteins: two partners sharing the same 3D residue
   footprint cannot bind simultaneously (XOR mutually exclusive), whereas
   disjoint patches support simultaneous ternary/higher-order assemblies (AND).
2. Phosphorylation-gated interface switches: kilid-predicted phosphorylation
   sites falling directly inside or within +/- window residues of a dimer
   interface footprint.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .calibration import CalibrationTier
from .store import DimerRecord


@dataclass(frozen=True)
class PartnerFootprint:
    complex_id: str
    partner_gene: str
    hub_residues: Tuple[int, ...]
    calibration_tier: str
    calibration_weight: float


@dataclass(frozen=True)
class PairwiseStericRelation:
    partner_1: str
    complex_id_1: str
    partner_2: str
    complex_id_2: str
    shared_residues: Tuple[int, ...]
    jaccard_overlap: float
    containment_overlap: float
    relation: str  # "XOR_MUTUALLY_EXCLUSIVE" | "PARTIAL_CLASH" | "AND_COMPATIBLE"


@dataclass(frozen=True)
class HubCompetitionAudit:
    hub_gene: str
    total_edges: int
    retained_edges: int
    pruned_abstained_edges: List[str]
    footprints: List[PartnerFootprint]
    pairwise_relations: List[PairwiseStericRelation]
    max_simultaneous_assembly: List[str]
    xor_clique_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hub_gene": self.hub_gene,
            "total_edges": self.total_edges,
            "retained_edges": self.retained_edges,
            "pruned_abstained_edges": self.pruned_abstained_edges,
            "footprints": [
                {**asdict(f), "hub_residues": list(f.hub_residues)} for f in self.footprints
            ],
            "pairwise_relations": [
                {**asdict(r), "shared_residues": list(r.shared_residues)}
                for r in self.pairwise_relations
            ],
            "max_simultaneous_assembly": self.max_simultaneous_assembly,
            "xor_clique_count": self.xor_clique_count,
        }


@dataclass(frozen=True)
class PhosphoInterfaceCollision:
    complex_id: str
    substrate_gene: str
    partner_gene: str
    phosphosite: str
    residue_index: int
    min_sequence_distance: int
    collision_class: str  # "DIRECT_INTERFACE_SWITCH" | "PROXIMAL_ALLOSTERIC_RING"
    kinase: Optional[str] = None
    kilid_tier: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _hub_footprint_for_record(hub: str, rec: DimerRecord) -> Optional[Tuple[str, Set[int]]]:
    h = hub.upper()
    if rec.chain_a_gene == h and rec.chain_b_gene == h:
        return f"{h}_HOMODIMER", set(rec.chain_a_interface_residues) | set(rec.chain_b_interface_residues)
    if rec.chain_a_gene == h:
        return rec.chain_b_gene, set(rec.chain_a_interface_residues)
    if rec.chain_b_gene == h:
        return rec.chain_a_gene, set(rec.chain_b_interface_residues)
    return None


def _max_independent_set(nodes: List[str], conflicts: Set[Tuple[int, int]]) -> List[str]:
    """Exact branch-and-bound maximum independent set (small hub degrees <= 30) with greedy fallback."""
    n = len(nodes)
    if n == 0:
        return []
    adj: List[Set[int]] = [set() for _ in range(n)]
    for u, v in conflicts:
        adj[u].add(v)
        adj[v].add(u)

    if n > 24:
        # Minimum-degree greedy fallback for giant hubs
        remaining = set(range(n))
        chosen: List[int] = []
        while remaining:
            u = min(remaining, key=lambda x: len(adj[x] & remaining))
            chosen.append(u)
            remaining -= {u} | adj[u]
        return [nodes[i] for i in chosen]

    best: List[int] = []

    def backtrack(idx: int, current: List[int], forbidden: Set[int]) -> None:
        nonlocal best
        if len(current) + (n - idx) <= len(best):
            return
        if idx == n:
            if len(current) > len(best):
                best = list(current)
            return
        if idx not in forbidden:
            current.append(idx)
            backtrack(idx + 1, current, forbidden | adj[idx])
            current.pop()
        backtrack(idx + 1, current, forbidden)

    backtrack(0, [], set())
    return [nodes[i] for i in best]


def audit_hub_competition(
    hub_gene: str,
    dimers: Sequence[DimerRecord],
    xor_jaccard_threshold: float = 0.25,
    xor_containment_threshold: float = 0.40,
    partial_containment_threshold: float = 0.15,
    include_abstained: bool = False,
) -> HubCompetitionAudit:
    """Audit steric XOR vs AND compatibility across all partners of a hub protein."""
    hub = hub_gene.upper()
    footprints: List[PartnerFootprint] = []
    footprint_sets: List[Set[int]] = []
    pruned: List[str] = []
    total_edges = 0

    for rec in dimers:
        extracted = _hub_footprint_for_record(hub, rec)
        if extracted is None:
            continue
        total_edges += 1
        partner_label, res_set = extracted
        cal = rec.calibrate()
        if not include_abstained and cal.tier == CalibrationTier.ABSTAIN_ARTIFACT:
            pruned.append(f"{rec.complex_id} ({partner_label})")
            continue
        footprints.append(
            PartnerFootprint(
                complex_id=rec.complex_id,
                partner_gene=partner_label,
                hub_residues=tuple(sorted(res_set)),
                calibration_tier=cal.tier.value,
                calibration_weight=cal.calibration_weight,
            )
        )
        footprint_sets.append(res_set)

    relations: List[PairwiseStericRelation] = []
    conflicts: Set[Tuple[int, int]] = set()
    xor_pairs = 0

    for i in range(len(footprints)):
        for j in range(i + 1, len(footprints)):
            s1, s2 = footprint_sets[i], footprint_sets[j]
            inter = sorted(s1 & s2)
            union_sz = len(s1 | s2)
            min_sz = min(len(s1), len(s2))
            jaccard = (len(inter) / union_sz) if union_sz else 0.0
            containment = (len(inter) / min_sz) if min_sz else 0.0

            if jaccard >= xor_jaccard_threshold or containment >= xor_containment_threshold:
                rel = "XOR_MUTUALLY_EXCLUSIVE"
                conflicts.add((i, j))
                xor_pairs += 1
            elif containment >= partial_containment_threshold or len(inter) >= 2:
                rel = "PARTIAL_CLASH"
                conflicts.add((i, j))
            else:
                rel = "AND_COMPATIBLE"

            relations.append(
                PairwiseStericRelation(
                    partner_1=footprints[i].partner_gene,
                    complex_id_1=footprints[i].complex_id,
                    partner_2=footprints[j].partner_gene,
                    complex_id_2=footprints[j].complex_id,
                    shared_residues=tuple(inter),
                    jaccard_overlap=round(jaccard, 4),
                    containment_overlap=round(containment, 4),
                    relation=rel,
                )
            )

    max_assembly = _max_independent_set([f.partner_gene for f in footprints], conflicts)
    return HubCompetitionAudit(
        hub_gene=hub,
        total_edges=total_edges,
        retained_edges=len(footprints),
        pruned_abstained_edges=pruned,
        footprints=footprints,
        pairwise_relations=relations,
        max_simultaneous_assembly=max_assembly,
        xor_clique_count=xor_pairs,
    )


def _parse_site_index(site_label: str) -> int:
    # Accepts formats like "S65", "PRKN_S65", "T160", "Y1068", "160"
    tail = site_label.strip().split("_")[-1]
    digits = "".join(ch for ch in tail if ch.isdigit())
    if not digits:
        raise ValueError(f"Could not extract residue index from phosphosite '{site_label}'")
    return int(digits)


def detect_phosphosite_collisions(
    dimers: Sequence[DimerRecord],
    phosphosites: Sequence[Dict[str, Any]],
    proximal_window: int = 3,
) -> List[PhosphoInterfaceCollision]:
    """Cross-check kilid phosphosite predictions against 3D dimer interface footprints."""
    collisions: List[PhosphoInterfaceCollision] = []
    for ps in phosphosites:
        sub = str(ps["substrate_gene"]).upper()
        site_label = str(ps["site"])
        pos = int(ps["residue_index"]) if "residue_index" in ps else _parse_site_index(site_label)
        kinase = ps.get("kinase")
        kilid_tier = ps.get("kilid_tier")

        for rec in dimers:
            cal = rec.calibrate()
            if cal.tier == CalibrationTier.ABSTAIN_ARTIFACT:
                continue

            checks: List[Tuple[str, List[int]]] = []
            if rec.chain_a_gene == sub:
                checks.append((rec.chain_b_gene, rec.chain_a_interface_residues))
            if rec.chain_b_gene == sub and rec.chain_b_gene != rec.chain_a_gene:
                checks.append((rec.chain_a_gene, rec.chain_b_interface_residues))

            for partner, residues in checks:
                if not residues:
                    continue
                min_dist = min(abs(pos - r) for r in residues)
                if min_dist == 0:
                    cls = "DIRECT_INTERFACE_SWITCH"
                elif min_dist <= proximal_window:
                    cls = "PROXIMAL_ALLOSTERIC_RING"
                else:
                    continue
                collisions.append(
                    PhosphoInterfaceCollision(
                        complex_id=rec.complex_id,
                        substrate_gene=sub,
                        partner_gene=partner,
                        phosphosite=site_label,
                        residue_index=pos,
                        min_sequence_distance=min_dist,
                        collision_class=cls,
                        kinase=kinase,
                        kilid_tier=kilid_tier,
                    )
                )
    return collisions


@dataclass(frozen=True)
class CompetitiveReleaseRow:
    complex_id: str
    partner_gene: str
    relation_to_inhibited: str  # "INHIBITED_TARGET" | "XOR_COMPETITOR" | "PARTIAL_CLASH" | "AND_INDEPENDENT"
    baseline_occupancy: float
    post_occupancy: float
    delta_occupancy: float
    relative_surge_pct: float
    bypass_risk: str  # "TARGET_SUPPRESSED" | "HIGH_BYPASS_SURGE" | "MODERATE_SURGE" | "INDEPENDENT_STABLE"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def simulate_competitive_release(
    hub_gene: str,
    dimers: Sequence[DimerRecord],
    inhibited_partner: str,
    expression: Optional[Dict[str, float]] = None,
    inhibition_fraction: float = 0.85,
) -> Dict[str, Any]:
    """Model mass-action steric competitive release when one partner on a hub is inhibited.

    On a steric XOR hub (e.g., KRAS Switch I binding RAF1, PIK3CA, RALGDS), suppressing
    one effector frees hub binding capacity across its XOR conflict patch, driving
    compensatory bypass occupancy onto the remaining XOR competitors. Disjoint AND
    partners (e.g., KRAS_HOMODIMER, or CDK2: CCNA2 vs CKS1B) sit on separate patches
    and show zero competitive spillover.
    """
    hub = hub_gene.upper()
    target_p = inhibited_partner.upper()
    inh = max(0.0, min(1.0, float(inhibition_fraction)))

    audit = audit_hub_competition(hub, dimers, include_abstained=False)
    if not audit.footprints:
        raise ValueError(f"No retained calibrated dimers found for hub '{hub}'")

    partners = [f.partner_gene for f in audit.footprints]
    if target_p not in partners:
        raise ValueError(f"Partner '{target_p}' not found among retained partners of {hub}: {partners}")

    # Build relation lookup vs inhibited partner
    rel_map: Dict[str, str] = {target_p: "INHIBITED_TARGET"}
    for r in audit.pairwise_relations:
        if r.partner_1 == target_p:
            rel_map[r.partner_2] = (
                "XOR_COMPETITOR" if r.relation == "XOR_MUTUALLY_EXCLUSIVE"
                else "PARTIAL_CLASH" if r.relation == "PARTIAL_CLASH"
                else "AND_INDEPENDENT"
            )
        elif r.partner_2 == target_p:
            rel_map[r.partner_1] = (
                "XOR_COMPETITOR" if r.relation == "XOR_MUTUALLY_EXCLUSIVE"
                else "PARTIAL_CLASH" if r.relation == "PARTIAL_CLASH"
                else "AND_INDEPENDENT"
            )

    # Effective binding affinity weight for each partner = calibration_weight * expression
    expr_lookup = {k.upper(): float(v) for k, v in (expression or {}).items()}
    hub_expr = expr_lookup.get(hub, 2.0)

    def _partner_expr(label: str) -> float:
        base_gene = hub if label.endswith("_HOMODIMER") else label
        return max(0.1, expr_lookup.get(base_gene, 1.5))

    # Partition into connected steric-conflict components (disjoint patches bind independently!)
    idx_by_p = {p: idx for idx, p in enumerate(partners)}
    adj: Dict[int, Set[int]] = {i: set() for i in range(len(partners))}
    for r in audit.pairwise_relations:
        if r.relation in ("XOR_MUTUALLY_EXCLUSIVE", "PARTIAL_CLASH"):
            u, v = idx_by_p[r.partner_1], idx_by_p[r.partner_2]
            adj[u].add(v)
            adj[v].add(u)

    visited: Set[int] = set()
    components: List[List[int]] = []
    for i in range(len(partners)):
        if i in visited:
            continue
        stack = [i]
        comp: List[int] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        components.append(comp)

    # Michaelis-like saturation constant on each patch (half-saturation K_d = 0.75)
    k_free = 0.75
    rows: List[CompetitiveReleaseRow] = []

    for comp in components:
        base_weights = {
            i: audit.footprints[i].calibration_weight * _partner_expr(audit.footprints[i].partner_gene)
            for i in comp
        }
        post_weights = {
            i: (base_weights[i] * (1.0 - inh) if audit.footprints[i].partner_gene == target_p else base_weights[i])
            for i in comp
        }
        z_base = k_free + sum(base_weights.values())
        z_post = k_free + sum(post_weights.values())

        for i in comp:
            fp = audit.footprints[i]
            occ_b = (hub_expr * base_weights[i]) / z_base
            occ_p = (hub_expr * post_weights[i]) / z_post
            delta = occ_p - occ_b
            pct = (100.0 * delta / occ_b) if occ_b > 1e-9 else 0.0
            rel = rel_map.get(fp.partner_gene, "AND_INDEPENDENT")
            if rel == "INHIBITED_TARGET":
                risk = "TARGET_SUPPRESSED"
            elif pct >= 20.0:
                risk = "HIGH_BYPASS_SURGE"
            elif pct >= 5.0:
                risk = "MODERATE_SURGE"
            else:
                risk = "INDEPENDENT_STABLE"

            rows.append(
                CompetitiveReleaseRow(
                    complex_id=fp.complex_id,
                    partner_gene=fp.partner_gene,
                    relation_to_inhibited=rel,
                    baseline_occupancy=round(occ_b, 4),
                    post_occupancy=round(occ_p, 4),
                    delta_occupancy=round(delta, 4),
                    relative_surge_pct=round(pct, 2),
                    bypass_risk=risk,
                )
            )

    rows.sort(key=lambda r: -r.relative_surge_pct)
    bypass_alerts = [r.partner_gene for r in rows if r.bypass_risk in ("HIGH_BYPASS_SURGE", "MODERATE_SURGE")]
    return {
        "hub_gene": hub,
        "inhibited_partner": target_p,
        "inhibition_fraction": inh,
        "bypass_escape_partners": bypass_alerts,
        "rows": [r.to_dict() for r in rows],
    }
