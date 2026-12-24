import ast
import json
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
    from shebeke.server import create_app
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestServerStaticInvariants(unittest.TestCase):
    def test_no_pydantic_models_nested_inside_create_app(self):
        """Regression guard against PEP 563 + FastAPI 422 bugs on Python 3.14."""
        server_path = Path(__file__).resolve().parents[1] / "src" / "shebeke" / "server.py"
        tree = ast.parse(server_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "create_app":
                nested_classes = [n.name for n in ast.walk(node) if isinstance(n, ast.ClassDef)]
                self.assertEqual(
                    nested_classes,
                    [],
                    f"Pydantic models must be at module scope, not inside create_app: {nested_classes}",
                )


@unittest.skipUnless(HAS_FASTAPI, "FastAPI/httpx not installed in this environment")
class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(":memory:"))

    def test_all_get_and_post_endpoints_return_200(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/favicon.ico").status_code, 204)
        self.assertEqual(self.client.get("/api/overview").status_code, 200)
        self.assertEqual(self.client.get("/api/dimers").status_code, 200)
        self.assertEqual(self.client.get("/api/hub/KRAS").status_code, 200)
        self.assertEqual(self.client.get("/api/ground/kras_luad_tumor_vs_bystander").status_code, 200)

        # Previously 422 POST endpoints must all return 200 OK!
        r_bridge = self.client.post(
            "/api/bridge/rewire",
            json={"cohort_id": "kras_luad_tumor_vs_bystander", "drug_name": "sotorasib", "target_gene_deltas": {"KRAS": -2.1}},
        )
        self.assertEqual(r_bridge.status_code, 200, r_bridge.text)

        r_router = self.client.post("/api/router", json={"prompt": "Audit KRAS hub steric XOR competition"})
        self.assertEqual(r_router.status_code, 200, r_router.text)
        self.assertTrue(r_router.json()["decision"]["allowed"])

        r_rel = self.client.post(
            "/api/steric-release",
            json={"hub_gene": "KRAS", "inhibited_partner": "RAF1", "cohort_id": "kras_luad_tumor_vs_bystander", "inhibition_fraction": 0.85},
        )
        self.assertEqual(r_rel.status_code, 200, r_rel.text)
        self.assertIn("PIK3CA", r_rel.json()["bypass_escape_partners"])

        la, lb = 12, 12
        r_pae = self.client.post(
            "/api/score-pae",
            json={
                "pae_full": [[2.0] * (la + lb) for _ in range(la + lb)],
                "len_a": la,
                "coords_a": [[i * 1.4, 0.0, 0.0] for i in range(la)],
                "coords_b": [[j * 1.4, 5.4, 0.0] for j in range(lb)],
                "plddt_a": [91.0] * la,
                "plddt_b": [90.0] * lb,
            },
        )
        self.assertEqual(r_pae.status_code, 200, r_pae.text)
        self.assertIn("pae_heatmap", r_pae.json())

        r_exp = self.client.get("/api/export/report?format=markdown")
        self.assertEqual(r_exp.status_code, 200)
        self.assertIn("shebeke", r_exp.text)


if __name__ == "__main__":
    unittest.main()
