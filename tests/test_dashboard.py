"""
tests/test_dashboard.py
-----------------------
Phase 5 dashboard serving, asset isolation, and frontend/backend contract tests.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app  # noqa: E402
from backend.groq_service import GroqService  # noqa: E402
from backend.ml_service import MLService  # noqa: E402


class TestPhase5Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ml = MLService()
        cls.app = create_app(ml_service=cls.ml, groq_service=GroqService(api_key=""))
        cls.client = cls.app.test_client()

    def test_root_serves_dashboard_html(self) -> None:
        with self.client.get("/") as resp:
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
        self.assertIn("TruthLens AI", html)
        self.assertIn("Analyze Article", html)
        self.assertIn("Machine Learning Analysis", html)
        self.assertIn("Groq AI Claim Analysis", html)
        self.assertIn("Evidence Retrieval", html)
        self.assertIn("About TruthLens AI", html)

    def test_allowed_frontend_assets_served(self) -> None:
        for asset in ("styles.css", "app.js", "config.js"):
            with self.client.get(f"/{asset}") as resp:
                self.assertEqual(resp.status_code, 200, f"Failed serving {asset}")

    def test_sensitive_paths_blocked_by_asset_allowlist(self) -> None:
        for blocked in (".env", "backend/app.py", "models/best_model.pkl", "nonexistent.js"):
            with self.client.get(f"/{blocked}") as resp:
                self.assertEqual(resp.status_code, 404, f"{blocked} should return 404")

    def test_frontend_files_contain_no_api_key_or_mock_predictions(self) -> None:
        frontend_dir = PROJECT_ROOT / "frontend"
        for name in ("index.html", "app.js", "config.js", "styles.css"):
            content = (frontend_dir / name).read_text(encoding="utf-8")
            self.assertNotIn("gsk_", content)
            self.assertNotIn("GROQ_API_KEY =", content)
            self.assertNotIn('"predicted_label":', content)
            self.assertNotIn('"class_probabilities":', content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
