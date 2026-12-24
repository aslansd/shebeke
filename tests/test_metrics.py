import unittest
import numpy as np
from shebeke.metrics import (
    compute_ipsae_directional,
    compute_lis,
    compute_pdockq2,
    score_dimer_matrices,
)


class TestMetrics(unittest.TestCase):
    def test_ipsae_confident_vs_empty(self):
        # 80-residue interacting domains -> d0(80) ~= 3.18 A, PAE=1.9 -> ipSAE ~= 0.74
        pae_ab = np.full((80, 80), 1.9)
        pae_ba = np.full((80, 80), 2.0)
        dist = np.full((80, 80), 7.5)
        res = compute_ipsae_directional(pae_ab, pae_ba, dist_ab=dist)
        self.assertGreater(res["ipsae_min"], 0.70)
        self.assertLess(res["ipsae_asymmetry"], 0.05)

        high_pae = np.full((80, 80), 25.0)
        empty = compute_ipsae_directional(high_pae, high_pae, dist_ab=dist)
        self.assertEqual(empty["ipsae_max"], 0.0)
        self.assertEqual(empty["n_valid_pae_pairs_ab"], 0)

    def test_ipsae_small_patch_d0_floor_prevents_inflation(self):
        # Dunbrack d0(n) floor = 1.0 A for n <= 27 prevents tiny lucky patches from inflating ipSAE
        pae = np.full((15, 15), 2.0)
        dist = np.full((15, 15), 6.0)
        res = compute_ipsae_directional(pae, pae, dist_ab=dist)
        self.assertAlmostEqual(res["ipsae_max"], 0.20, places=2)

    def test_ipsae_directional_asymmetry(self):
        pae_ab = np.full((80, 80), 1.8)
        pae_ba = np.full((80, 80), 5.6)
        dist = np.full((80, 80), 7.0)
        res = compute_ipsae_directional(pae_ab, pae_ba, dist_ab=dist)
        self.assertGreater(res["ipsae_ab"], 0.72)
        self.assertLess(res["ipsae_ba"], 0.35)
        self.assertGreater(res["ipsae_asymmetry"], 0.40)

    def test_pdockq2_and_contact_footprints(self):
        dist = np.full((12, 10), 20.0)
        dist[2:7, 1:6] = 5.5
        pae_ab = np.full((12, 10), 2.5)
        pae_ba = np.full((10, 12), 2.5)
        res = compute_pdockq2(dist, pae_ab, pae_ba, [92.0] * 12, [90.0] * 10)
        self.assertGreater(res["pdockq2_min"], 0.60)
        self.assertEqual(res["n_contacts_8a"], 25)
        self.assertEqual(res["chain_a_interface_residues"], (3, 4, 5, 6, 7))
        self.assertEqual(res["chain_b_interface_residues"], (2, 3, 4, 5, 6))

    def test_pdockq2_zero_contacts(self):
        dist = np.full((8, 8), 25.0)
        pae = np.full((8, 8), 2.0)
        res = compute_pdockq2(dist, pae, pae, [95.0] * 8, [95.0] * 8)
        self.assertEqual(res["pdockq2_min"], 0.0)
        self.assertEqual(res["n_contacts_8a"], 0)

    def test_lis_bounds(self):
        pae = np.full((10, 10), 3.0)
        lis = compute_lis(pae, pae)
        self.assertAlmostEqual(lis["lis_mean"], 0.75, places=3)

    def test_score_dimer_matrices_end_to_end(self):
        la, lb = 75, 75
        pae = np.full((la + lb, la + lb), 24.0)
        pae[:la, la:] = 1.9
        pae[la:, :la] = 2.0
        # Compact 3D patch with realistic 5.4 A interface separation
        coords_a = np.array([[(i % 5) * 2.2, (i // 5) * 1.4, 0.0] for i in range(la)])
        coords_b = np.array([[(j % 5) * 2.2, (j // 5) * 1.4, 5.4] for j in range(lb)])
        m = score_dimer_matrices(pae, la, coords_a, coords_b, [92.0] * la, [91.0] * lb)
        self.assertGreater(m.pdockq2_min, 0.65)
        self.assertGreater(m.ipsae_min, 0.65)
        self.assertGreater(m.lis_mean, 0.80)
        self.assertGreater(m.n_contacts_8a, 50)


if __name__ == "__main__":
    unittest.main()
