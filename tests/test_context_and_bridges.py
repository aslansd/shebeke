import unittest
from shebeke.bridges import FunctionGemmaRouter, KilidDermanBridge, ProvenanceLedger
from shebeke.context import builtin_cohorts, ground_interactome_paired
from shebeke.service import DEFAULT_KILID_PHOSPHOSITES
from shebeke.store import ShebekeStore


class TestContextAndBridges(unittest.TestCase):
    def setUp(self):
        self.store = ShebekeStore(":memory:")
        self.store.seed_demo()
        self.cohorts = builtin_cohorts()

    def tearDown(self):
        self.store.close()

    def test_paired_tumor_grounding_selectivity(self):
        grounded = ground_interactome_paired(
            self.store.list_dimers(), self.cohorts["kras_luad_tumor_vs_bystander"]
        )
        by_id = {g.complex_id: g for g in grounded}
        self.assertEqual(by_id["AF-0000000210769001"].context_verdict, "TARGET_ENRICHED")  # CDK2-CCNA2
        self.assertEqual(by_id["AF-0000000211090101"].context_verdict, "TARGET_ENRICHED")  # KRAS-RAF1
        self.assertEqual(by_id["AF-TRAP-PLDDT-001"].context_verdict, "STRUCTURAL_ABSTAIN")
        self.assertEqual(by_id["AF-0000000211200401"].context_verdict, "SILENT_UNEXPRESSED")  # Synaptic in lung

    def test_paired_synaptic_grounding(self):
        grounded = ground_interactome_paired(
            self.store.list_dimers(), self.cohorts["cortical_excitatory_ltp_vs_resting"]
        )
        by_id = {g.complex_id: g for g in grounded}
        self.assertEqual(by_id["AF-0000000211200401"].context_verdict, "TARGET_ENRICHED")  # DLG4-GRIN2B
        self.assertEqual(by_id["AF-0000000211200402"].context_verdict, "TARGET_ENRICHED")  # DLG4-SYNGAP1

    def test_kilid_derman_bridge_pareto_frontier(self):
        bridge = KilidDermanBridge()
        res = bridge.simulate_rewiring(
            dimers=self.store.list_dimers(),
            cohort=self.cohorts["kras_luad_tumor_vs_bystander"],
            drug_name="sotorasib_plus_cdk2i",
            target_gene_deltas={"KRAS": -2.2, "CDK2": -1.8},
            kilid_phosphosites=DEFAULT_KILID_PHOSPHOSITES,
        )
        self.assertGreater(len(res["pareto_frontier_ids"]), 0)
        self.assertGreater(len(res["phospho_interface_collisions"]), 0)

    def test_functiongemma_router_allowlist_and_guardrail(self):
        router = FunctionGemmaRouter()
        ok = router.route("Check KRAS steric XOR clashes", ["KRAS", "CDK2"], list(self.cohorts.keys()))
        self.assertTrue(ok["allowed"])
        self.assertEqual(ok["tool"], "audit_hub")
        self.assertEqual(ok["arguments"]["hub_gene"], "KRAS")

        blocked = router.route("Prescribe clinical dose for patient", ["KRAS"], list(self.cohorts.keys()))
        self.assertFalse(blocked["allowed"])
        self.assertIsNone(blocked["tool"])

    def test_provenance_sha256_determinism(self):
        ledger = ProvenanceLedger()
        r1 = ledger.record("audit_hub", {"hub": "KRAS"}, {"xor": 3})
        r2 = ledger.record("audit_hub", {"hub": "KRAS"}, {"xor": 3})
        self.assertEqual(r1.params_sha256, r2.params_sha256)
        self.assertEqual(r1.result_sha256, r2.result_sha256)
        self.assertEqual(len(r1.params_sha256), 64)


if __name__ == "__main__":
    unittest.main()
