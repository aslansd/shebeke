import csv
import tempfile
import unittest
from pathlib import Path

from shebeke.steric import audit_hub_competition, detect_phosphosite_collisions
from shebeke.store import ShebekeStore


class TestStoreAndSteric(unittest.TestCase):
    def setUp(self):
        self.store = ShebekeStore(":memory:")
        self.store.seed_demo()

    def tearDown(self):
        self.store.close()

    def test_demo_seed_count_and_query(self):
        self.assertEqual(self.store.count(), 15)
        kras = self.store.list_dimers(gene="KRAS")
        self.assertEqual(len(kras), 5)  # RAF1, PIK3CA, RALGDS, KRAS homodimer, HBB trap

    def test_csv_ingest_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "extra.csv"
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "complex_id", "chain_a_uniprot", "chain_a_gene", "chain_b_uniprot", "chain_b_gene",
                        "pdockq2_min", "ipsae_min", "ipsae_max", "lis_mean", "iptm",
                        "interface_plddt", "n_contacts_8a", "chain_a_interface_residues", "chain_b_interface_residues",
                    ],
                )
                w.writeheader()
                w.writerow({
                    "complex_id": "AF-TEST-001", "chain_a_uniprot": "P1", "chain_a_gene": "BRAF",
                    "chain_b_uniprot": "P2", "chain_b_gene": "MAP2K1",
                    "pdockq2_min": 0.65, "ipsae_min": 0.72, "ipsae_max": 0.75, "lis_mean": 0.62, "iptm": 0.77,
                    "interface_plddt": 90.0, "n_contacts_8a": 40,
                    "chain_a_interface_residues": "600,601,602", "chain_b_interface_residues": "218,220,222",
                })
            n = self.store.ingest_file(p)
            self.assertEqual(n, 1)
            rec = self.store.get("AF-TEST-001")
            self.assertIsNotNone(rec)
            self.assertEqual(rec.chain_a_interface_residues, [600, 601, 602])

    def test_kras_hub_xor_competition_and_homodimer_and_compatibility(self):
        audit = audit_hub_competition("KRAS", self.store.list_dimers(gene="KRAS"))
        # Planted HBB trap must be pruned automatically
        self.assertEqual(audit.retained_edges, 4)
        self.assertEqual(len(audit.pruned_abstained_edges), 1)
        # RAF1, PIK3CA, RALGDS are pairwise XOR -> 3 XOR pairs
        self.assertEqual(audit.xor_clique_count, 3)
        # Max simultaneous assembly = 1 Switch I effector + KRAS_HOMODIMER = 2
        self.assertEqual(len(audit.max_simultaneous_assembly), 2)
        self.assertIn("KRAS_HOMODIMER", audit.max_simultaneous_assembly)

    def test_cdk2_hub_and_ternary_assembly(self):
        audit = audit_hub_competition("CDK2", self.store.list_dimers(gene="CDK2"))
        self.assertEqual(audit.retained_edges, 2)
        self.assertEqual(audit.xor_clique_count, 0)
        self.assertEqual(set(audit.max_simultaneous_assembly), {"CCNA2", "CKS1B"})

    def test_dlg4_synaptic_and_assembly(self):
        audit = audit_hub_competition("DLG4", self.store.list_dimers(gene="DLG4"))
        self.assertEqual(set(audit.max_simultaneous_assembly), {"GRIN2B", "SYNGAP1"})

    def test_kilid_phosphosite_interface_switch_detection(self):
        collisions = detect_phosphosite_collisions(
            self.store.list_dimers(),
            [
                {"substrate_gene": "CDK2", "site": "T160", "kinase": "CDK7", "kilid_tier": "DIRECT_CANDIDATE"},
                {"substrate_gene": "PRKN", "site": "S65", "kinase": "PINK1", "kilid_tier": "SINGLETON_RESCUE"},
                {"substrate_gene": "GRIN2B", "site": "S1480", "kinase": "CSNK2A1", "kilid_tier": "DIRECT_CANDIDATE"},
            ],
        )
        pairs = {(c.substrate_gene, c.partner_gene, c.collision_class) for c in collisions}
        self.assertIn(("CDK2", "CCNA2", "DIRECT_INTERFACE_SWITCH"), pairs)
        self.assertIn(("PRKN", "PINK1", "DIRECT_INTERFACE_SWITCH"), pairs)
        self.assertIn(("GRIN2B", "DLG4", "DIRECT_INTERFACE_SWITCH"), pairs)


if __name__ == "__main__":
    unittest.main()
