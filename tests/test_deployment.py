"""
tests/test_deployment.py
------------------------
Phase 7 Render deployment readiness, WSGI entrypoint, artefact availability,
requirements hygiene, and gitignore verification tests.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestPhase7Deployment(unittest.TestCase):
    def test_wsgi_app_imports_and_loads_artefacts_from_any_cwd(self) -> None:
        # Import backend.app:app in a fresh Python subprocess started in a temporary cwd
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = (
                "import sys; "
                f"sys.path.insert(0, r'{PROJECT_ROOT}'); "
                "from backend.app import app; "
                "client = app.test_client(); "
                "r = client.get('/health'); "
                "assert r.status_code == 200, r.data; "
                "d = r.get_json(); "
                "assert d['status'] == 'ok'; "
                "assert d['ml_model']['loaded'] is True; "
                "assert d['ml_model']['vectorizer_loaded'] is True; "
                "r_root = client.get('/'); "
                "assert r_root.status_code == 200; "
                "print('WSGI_OK')"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")
            self.assertIn("WSGI_OK", proc.stdout)

    def test_required_runtime_model_artefacts_exist(self) -> None:
        models_dir = PROJECT_ROOT / "models"
        for fname in ("best_model.pkl", "tfidf_vectorizer.pkl", "model_selection.json"):
            fpath = models_dir / fname
            self.assertTrue(fpath.exists(), f"Missing runtime artefact: {fname}")
            self.assertGreater(fpath.stat().st_size, 0)

    def test_requirements_txt_has_gunicorn_and_no_training_only_deps(self) -> None:
        req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        lower = req_text.lower()
        for pkg in ("gunicorn==", "flask==", "flask-cors==", "groq==", "scikit-learn==1.9.1", "joblib==1.6.0"):
            self.assertIn(pkg, lower)
        for train_only in ("matplotlib", "seaborn"):
            self.assertNotIn(train_only, lower)

    def test_render_yaml_is_safe_and_matches_runtime(self) -> None:
        render_yaml = (PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120 backend.app:app", render_yaml)
        self.assertIn("healthCheckPath: /health", render_yaml)
        self.assertIn('value: "3.11.9"', render_yaml)
        self.assertIn("openai/gpt-oss-120b", render_yaml)
        self.assertIn("sync: false", render_yaml)
        self.assertNotIn("gsk_", render_yaml)
        self.assertNotIn('"*"', render_yaml)
        self.assertNotIn("'*'", render_yaml)

    def test_gitignore_excludes_secrets_and_data_but_keeps_models(self) -> None:
        gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in (".env", "venv/", "data/", "models_smoke/", "training_backup_before_phase3/"):
            self.assertIn(pattern, gi)
        self.assertNotIn("models/", gi.replace("models_smoke/", ""))

    def test_render_external_url_supported_without_wildcard(self) -> None:
        from backend.app import _parse_allowed_origins

        with patch.dict(
            os.environ,
            {"RENDER_EXTERNAL_URL": "https://truthlens-ai.onrender.com"},
            clear=False,
        ):
            origins = _parse_allowed_origins("chrome-extension://abcdefghijklmnopabcdefghijklmnop,*")
        self.assertNotIn("*", origins)
        self.assertIn("chrome-extension://abcdefghijklmnopabcdefghijklmnop", origins)
        self.assertIn("https://truthlens-ai.onrender.com", origins)

    def test_frontend_and_extension_include_cold_start_timeout_handling(self) -> None:
        fe_app = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        ext_popup = (PROJECT_ROOT / "extension" / "popup.js").read_text(encoding="utf-8")
        for src in (fe_app, ext_popup):
            self.assertIn("AbortController", src)
            self.assertIn("Render cold start", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
