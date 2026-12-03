"""
tests/test_extension.py
-----------------------
Phase 6 Chrome Extension manifest, security, configuration, and backend CORS tests.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTENSION_DIR = PROJECT_ROOT / "extension"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import _parse_allowed_origins, create_app  # noqa: E402
from backend.groq_service import GroqService  # noqa: E402
from backend.ml_service import MLService  # noqa: E402


class TestPhase6Extension(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ml = MLService()

    def test_manifest_mv3_and_minimum_permissions(self) -> None:
        manifest_path = EXTENSION_DIR / "manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest.get("manifest_version"), 3)
        self.assertEqual(set(manifest.get("permissions", [])), {"activeTab", "scripting"})

        host_perms = manifest.get("host_permissions", [])
        allowed_backends = {
            "https://truthlens-6uct.onrender.com/*",
            "http://127.0.0.1:5000/*",
            "http://localhost:5000/*",
        }
        self.assertTrue(
            any(origin in host_perms for origin in ("https://truthlens-6uct.onrender.com/*", "http://127.0.0.1:5000/*"))
        )
        for perm in host_perms:
            self.assertIn(perm, allowed_backends)
        for forbidden in ("<all_urls>", "*://*/*", "http://*/*", "https://*/*"):
            self.assertNotIn(forbidden, host_perms)

        popup_file = manifest.get("action", {}).get("default_popup")
        self.assertTrue(popup_file)
        self.assertTrue((EXTENSION_DIR / popup_file).exists())

    def test_extension_files_have_no_secrets_or_unsafe_innerhtml(self) -> None:
        for fname in ("manifest.json", "config.js", "content.js", "popup.html", "popup.css", "popup.js"):
            fpath = EXTENSION_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing {fname}")
            content = fpath.read_text(encoding="utf-8")
            self.assertNotIn("gsk_", content)
            self.assertNotIn("GROQ_API_KEY =", content)
            self.assertNotIn("innerHTML", content)

    def test_config_js_has_valid_backend_api_url(self) -> None:
        cfg_text = (EXTENSION_DIR / "config.js").read_text(encoding="utf-8")
        uncommented_lines = [
            line.strip()
            for line in cfg_text.splitlines()
            if line.strip() and not line.strip().startswith("//")
        ]
        api_lines = [line for line in uncommented_lines if "API_BASE_URL:" in line]
        self.assertEqual(len(api_lines), 1)
        self.assertTrue(
            'API_BASE_URL: "https://truthlens-6uct.onrender.com"' in api_lines[0]
            or 'API_BASE_URL: "http://127.0.0.1:5000"' in api_lines[0]
        )

    def test_backend_cors_for_chrome_extension_origin_without_wildcard(self) -> None:
        ext_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
        other_ext = "chrome-extension://zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"

        origins = _parse_allowed_origins(f"http://127.0.0.1:5000,*,{ext_origin}")
        self.assertNotIn("*", origins)
        self.assertIn(ext_origin, origins)

        app = create_app(
            ml_service=self.ml,
            groq_service=GroqService(api_key=""),
            allowed_origins=origins,
        )
        client = app.test_client()

        ok_health = client.get("/health", headers={"Origin": ext_origin})
        self.assertEqual(ok_health.headers.get("Access-Control-Allow-Origin"), ext_origin)

        ok_analyze = client.post(
            "/api/analyze",
            headers={"Origin": ext_origin},
            json={
                "title": "Senate infrastructure committee vote",
                "body": (
                    "WASHINGTON (Reuters) - Lawmakers voted on Tuesday to advance a "
                    "committee infrastructure bill covering bridges and rail safety."
                ),
            },
        )
        self.assertEqual(ok_analyze.status_code, 200)
        self.assertEqual(ok_analyze.headers.get("Access-Control-Allow-Origin"), ext_origin)

        blocked = client.get("/health", headers={"Origin": other_ext})
        self.assertIsNone(blocked.headers.get("Access-Control-Allow-Origin"))

    def test_content_script_supports_listing_cards_and_hindu_structure(self) -> None:
        content_js = (EXTENSION_DIR / "content.js").read_text(encoding="utf-8")
        for token in (
            "listing_card",
            "full_article",
            ".articlebodycontent",
            ".story-card",
            ".element",
            "h3.title a[href]",
            "detectListingCards",
            "detectFullArticleCandidates",
            "__truthlensFetchSameOriginArticle",
        ):
            self.assertIn(token, content_js)

    def test_content_script_respects_paywalls_captchas_and_access_controls(self) -> None:
        content_js = (EXTENSION_DIR / "content.js").read_text(encoding="utf-8")
        for token in (
            "isAccessibleForFree",
            ".articlepaywall",
            "tinypass.com",
            "cf-challenge",
            "g-recaptcha",
            "h-captcha",
            "access_restricted",
            'credentials: "omit"',
        ):
            self.assertIn(token, content_js)

    def test_popup_supports_listing_selection_fetch_and_open_article(self) -> None:
        popup_html = (EXTENSION_DIR / "popup.html").read_text(encoding="utf-8")
        popup_js = (EXTENSION_DIR / "popup.js").read_text(encoding="utf-8")
        for element_id in ("fetch-article-btn", "open-article-btn", "candidate-list", "preview-url-box"):
            self.assertIn(element_id, popup_html)
            self.assertIn(element_id, popup_js)
        self.assertIn("chrome.tabs.create", popup_js)
        self.assertIn("listing_card", popup_js)
        self.assertIn("isPaywalled", popup_js)

    def test_content_js_ignores_related_topics_and_prefers_article_headline(self) -> None:
        content_js = (EXTENSION_DIR / "content.js").read_text(encoding="utf-8")
        self.assertIn("IGNORED_HEADINGS", content_js)
        self.assertIn('"related topics"', content_js)
        self.assertIn('"related stories"', content_js)
        self.assertIn(".related-topics", content_js)
        self.assertIn("isIgnoredHeading", content_js)
        self.assertIn("getJsonLdHeadline", content_js)
        self.assertIn("meta[property='og:title']", content_js)
        self.assertIn("meta[name='twitter:title']", content_js)
        self.assertIn("doc.title", content_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
