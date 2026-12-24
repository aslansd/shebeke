import unittest
from shebeke.calibration import CalibrationTier, calibrate_dimer


class TestCalibration(unittest.TestCase):
    def test_confident_complex(self):
        c = calibrate_dimer(pdockq2_min=0.71, ipsae_min=0.78, ipsae_max=0.81, lis_mean=0.69, iptm=0.83, interface_plddt=93.0)
        self.assertEqual(c.tier, CalibrationTier.CONFIDENT_COMPLEX)
        self.assertTrue(c.passes_afdb_2026_gate)
        self.assertEqual(c.silent_failure_flags, [])

    def test_asymmetric_motif_rescue_and_tail_dilution_flag(self):
        c = calibrate_dimer(pdockq2_min=0.45, ipsae_min=0.42, ipsae_max=0.74, lis_mean=0.51, iptm=0.42, interface_plddt=84.0)
        self.assertEqual(c.tier, CalibrationTier.ASYMMETRIC_MOTIF_RESCUE)
        self.assertIn("IPTM_TAIL_DILUTION", c.silent_failure_flags)
        self.assertIn("DIRECTIONAL_PAE_ASYMMETRY", c.silent_failure_flags)

    def test_transient_tier(self):
        c = calibrate_dimer(pdockq2_min=0.205, ipsae_min=0.41, ipsae_max=0.53, lis_mean=0.38, iptm=0.48, interface_plddt=76.0)
        self.assertEqual(c.tier, CalibrationTier.TRANSIENT_OR_FLEXIBLE)
        self.assertFalse(c.passes_afdb_2026_gate)

    def test_monomer_plddt_trap_abstains(self):
        c = calibrate_dimer(pdockq2_min=0.09, ipsae_min=0.14, ipsae_max=0.18, lis_mean=0.11, iptm=0.31, interface_plddt=91.5)
        self.assertEqual(c.tier, CalibrationTier.ABSTAIN_ARTIFACT)
        self.assertEqual(c.calibration_weight, 0.0)
        self.assertIn("MONOMER_PLDDT_TRAP", c.silent_failure_flags)

    def test_disordered_packing_trap_abstains(self):
        c = calibrate_dimer(pdockq2_min=0.06, ipsae_min=0.09, ipsae_max=0.21, lis_mean=0.14, iptm=0.22, interface_plddt=54.0, n_contacts_8a=7)
        self.assertEqual(c.tier, CalibrationTier.ABSTAIN_ARTIFACT)
        self.assertIn("DISORDERED_PACKING_ARTIFACT", c.silent_failure_flags)


if __name__ == "__main__":
    unittest.main()
