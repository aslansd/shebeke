import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from shebeke.cli import main as cli_main
from shebeke.service import ShebekeService


class TestServiceAndCLI(unittest.TestCase):
    def test_service_end_to_end_and_provenance_accumulation(self):
        svc = ShebekeService(":memory:")
        ov = svc.overview()
        self.assertEqual(ov["total_dimers"], 15)
        hub = svc.audit_hub("KRAS")
        self.assertEqual(hub["xor_clique_count"], 3)
        gnd = svc.ground_cohort("kras_luad_tumor_vs_bystander")
        self.assertEqual(len(gnd["grounded_edges"]), 15)
        routed = svc.query_router("Audit CDK2 hub steric competition")
        self.assertTrue(routed["decision"]["allowed"])
        self.assertEqual(routed["result"]["hub_gene"], "CDK2")
        self.assertGreaterEqual(len(svc.ledger.recent()), 3)
        svc.close()

    def test_cli_seed_and_hub_commands(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "test.db")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["seed", "--out", db])
            self.assertEqual(rc, 0)
            seeded = json.loads(buf.getvalue())
            self.assertEqual(seeded["count"], 15)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--db", db, "hub", "KRAS"])
            self.assertEqual(rc2, 0)
            hub_out = json.loads(buf2.getvalue())
            self.assertEqual(hub_out["hub_gene"], "KRAS")
            self.assertEqual(hub_out["xor_clique_count"], 3)

    def test_static_html_is_zero_cdn(self):
        html = (Path(__file__).resolve().parents[1] / "src" / "shebeke" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("https://cdn", html)
        self.assertNotIn("unpkg.com", html)
        self.assertNotIn("jsdelivr.net", html)
        self.assertIn("shebeke", html)


if __name__ == "__main__":
    unittest.main()
