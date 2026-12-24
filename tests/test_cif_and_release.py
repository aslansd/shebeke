import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from shebeke.cif import audit_structure_and_pae, parse_mmcif_chains, parse_pae_json, parse_pdb_chains
from shebeke.service import ShebekeService


def _make_synthetic_mmcif(la: int = 75, lb: int = 75, z_sep: float = 5.4, plddt: float = 92.0) -> str:
    lines = [
        "data_synthetic_dimer",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
    ]
    atom_id = 1
    for i in range(la):
        x, y, z = (i % 5) * 2.2, (i // 5) * 1.4, 0.0
        lines.append(f"ATOM {atom_id} CA ALA A {101 + i} {x:.3f} {y:.3f} {z:.3f} {plddt:.2f}")
        atom_id += 1
        lines.append(f"ATOM {atom_id} CB ALA A {101 + i} {x:.3f} {y:.3f} {z + 0.5:.3f} {plddt:.2f}")
        atom_id += 1
    for j in range(lb):
        x, y, z = (j % 5) * 2.2, (j // 5) * 1.4, z_sep
        lines.append(f"ATOM {atom_id} CA GLY B {201 + j} {x:.3f} {y:.3f} {z:.3f} {plddt:.2f}")
        atom_id += 1
    return "\n".join(lines) + "\n"


def _make_synthetic_pdb(la: int = 10, lb: int = 10) -> str:
    lines = []
    aid = 1
    for i in range(la):
        lines.append(f"ATOM  {aid:5d}  CA  ALA A{i+1:4d}    {i*1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 91.50           C")
        aid += 1
    for j in range(lb):
        lines.append(f"ATOM  {aid:5d}  CA  ALA B{j+1:4d}    {j*1.5:8.3f}{5.0:8.3f}{0.0:8.3f}  1.00 88.00           C")
        aid += 1
    return "\n".join(lines) + "\n"


class TestCifAndRelease(unittest.TestCase):
    def test_parse_mmcif_cb_and_gly_ca_fallback(self):
        cif = _make_synthetic_mmcif(la=12, lb=10)
        chains = parse_mmcif_chains(cif)
        self.assertEqual(list(chains.keys()), ["A", "B"])
        self.assertEqual(len(chains["A"].residue_numbers), 12)
        self.assertEqual(chains["A"].residue_numbers[0], 101)
        self.assertAlmostEqual(float(chains["A"].coords[0, 2]), 0.5, places=3)  # ALA uses CB
        self.assertAlmostEqual(float(chains["B"].coords[0, 2]), 5.4, places=3)  # GLY falls back to CA

    def test_parse_pdb_chains(self):
        chains = parse_pdb_chains(_make_synthetic_pdb(8, 6))
        self.assertEqual(len(chains["A"].residue_numbers), 8)
        self.assertEqual(len(chains["B"].residue_numbers), 6)

    def test_parse_all_three_pae_schemas(self):
        mat = [[1.0, 2.0], [2.0, 1.0]]
        self.assertEqual(parse_pae_json(json.dumps([{"predicted_aligned_error": mat}])).shape, (2, 2))
        self.assertEqual(parse_pae_json(json.dumps({"pae": mat})).shape, (2, 2))
        self.assertEqual(parse_pae_json(json.dumps({"predicted_aligned_error": mat})).shape, (2, 2))

    def test_audit_structure_and_pae_end_to_end_and_save(self):
        la, lb = 75, 75
        cif = _make_synthetic_mmcif(la=la, lb=lb, z_sep=5.4, plddt=92.0)
        pae = np.full((la + lb, la + lb), 1.9).tolist()
        pae_json = json.dumps({"pae": pae})

        svc = ShebekeService(":memory:")
        res = svc.audit_cif_pae(
            structure_text=cif,
            pae_json_text=pae_json,
            filename="af3_demo.cif",
            chain_a_gene="BRAF",
            chain_b_gene="MEK1",
            save_to_store=True,
        )
        self.assertEqual(res["calibration"]["tier"], "CONFIDENT_COMPLEX")
        self.assertEqual(res["pae_heatmap"]["size"], 36)
        self.assertIsNotNone(res["saved_complex_id"])
        self.assertIsNotNone(svc.store.get(res["saved_complex_id"]))
        # Residue numbers should map to original mmCIF numbering (101+)
        self.assertGreaterEqual(min(res["metrics"]["chain_a_interface_residues"]), 101)
        svc.close()

    def test_competitive_release_xor_surge_vs_and_stability(self):
        svc = ShebekeService(":memory:")
        kras_rel = svc.simulate_steric_release("KRAS", "RAF1", cohort_id="kras_luad_tumor_vs_bystander", inhibition_fraction=0.85)
        rows = {r["partner_gene"]: r for r in kras_rel["rows"]}
        # RAF1 suppressed -> XOR competitors PIK3CA & RALGDS surge significantly!
        self.assertEqual(rows["RAF1"]["bypass_risk"], "TARGET_SUPPRESSED")
        self.assertGreater(rows["PIK3CA"]["relative_surge_pct"], 25.0)
        self.assertGreater(rows["RALGDS"]["relative_surge_pct"], 25.0)
        self.assertIn("PIK3CA", kras_rel["bypass_escape_partners"])
        # AND-compatible KRAS_HOMODIMER sits on a disjoint patch -> 0.0% spillover!
        self.assertAlmostEqual(rows["KRAS_HOMODIMER"]["relative_surge_pct"], 0.0, places=3)
        self.assertEqual(rows["KRAS_HOMODIMER"]["bypass_risk"], "INDEPENDENT_STABLE")

        # CDK2 (CCNA2 + CKS1B are AND-compatible) -> inhibiting CCNA2 causes 0% surge on CKS1B
        cdk2_rel = svc.simulate_steric_release("CDK2", "CCNA2", cohort_id="kras_luad_tumor_vs_bystander")
        self.assertEqual(cdk2_rel["bypass_escape_partners"], [])
        svc.close()

    def test_markdown_export_contains_provenance_and_dimers(self):
        svc = ShebekeService(":memory:")
        svc.audit_hub("KRAS")
        rep = svc.export_report()
        self.assertIn("AF-0000000211090101", rep["markdown"])
        self.assertIn("audit_hub", rep["markdown"])
        svc.close()


if __name__ == "__main__":
    unittest.main()
