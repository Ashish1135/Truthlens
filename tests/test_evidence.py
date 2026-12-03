"""
tests/test_evidence.py
----------------------
Phase 8 unit & integration tests for `backend/evidence_service.py` (Output 3 of 3).
Uses `httpx.MockTransport` — makes zero real network calls and never touches
`models/`, `data/`, or `training/`.

Run from the project root:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import logging
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app  # noqa: E402
from backend.evidence_service import (  # noqa: E402
    MAX_QUERY_CHARS,
    EvidenceService,
    build_search_query,
)
from backend.groq_service import GroqService  # noqa: E402
from tests.test_backend import (  # noqa: E402
    SYNTHETIC_REAL_BODY,
    SYNTHETIC_REAL_TITLE,
    _mock_groq_client_returning,
)


class _StubMLService:
    """Lightweight deterministic ML stub so evidence integration tests never load pickles."""

    model_version = "stub-logreg-c25"
    model_name = "Logistic Regression (C=25)"
    is_ready = True

    def health_summary(self):
        return {
            "ready": True,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "selected_by": "stub",
        }

    def preprocess(self, title: str, body: str):
        clean_title = str(title or "").strip()
        clean_body = str(body or "").strip()
        return {
            "clean_title": clean_title,
            "clean_body": clean_body,
            "clean_body_chars": len(clean_body),
        }

    def predict(self, title: str, body: str):
        return {
            "status": "completed",
            "label": "Real",
            "confidence": 0.91,
            "probabilities": {"Fake": 0.09, "Real": 0.91},
            "decision_score": 2.31,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "top_indicators": [],
            "style_signals": {"word_count": len(body.split())},
            "note": "Stub ML prediction.",
        }


class EvidenceServiceTests(unittest.TestCase):
    def test_01_not_configured_when_keys_missing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            service = EvidenceService(tavily_api_key="", google_fact_check_api_key="")
        self.assertFalse(service.is_configured)
        self.assertEqual(service.active_providers, [])
        self.assertEqual(
            service.health_summary(),
            {"configured": False, "status": "not_configured", "providers": []},
        )

        result = service.retrieve(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)
        self.assertEqual(result["status"], "not_configured")
        self.assertFalse(result["configured"])
        self.assertEqual(result["providers"], [])
        self.assertEqual(result["providers_used"], [])
        self.assertEqual(result["fact_checks"], [])
        self.assertEqual(result["related_sources"], [])
        self.assertEqual(result["sources"], [])

    def test_02_build_search_query_respects_limit_and_fallbacks(self) -> None:
        claims = [
            {
                "claim": "Lawmakers approved regional rail maintenance and municipal water upgrades",
                "category": "factual_claim",
                "verification_note": "Check committee vote record.",
            }
        ]
        q1 = build_search_query("Senate panel passes funding bill", SYNTHETIC_REAL_BODY, claims)
        self.assertLessEqual(len(q1), MAX_QUERY_CHARS)
        self.assertIn("Senate panel passes funding bill", q1)
        self.assertIn("regional rail maintenance", q1)

        long_title = "Very long news headline " * 15
        q_long = build_search_query(long_title, SYNTHETIC_REAL_BODY, claims)
        self.assertLessEqual(len(q_long), MAX_QUERY_CHARS)

        q_claims_only = build_search_query("", SYNTHETIC_REAL_BODY, claims)
        self.assertIn("regional rail maintenance", q_claims_only)
        self.assertLessEqual(len(q_claims_only), MAX_QUERY_CHARS)

        q_body_only = build_search_query(
            "",
            "First sentence explains the municipal transit vote in detail. Second sentence adds commentary.",
            None,
        )
        self.assertIn("municipal transit vote", q_body_only)
        self.assertNotIn("Second sentence", q_body_only)

    def test_03_tavily_success_and_url_sanitization(self) -> None:
        secret = "tvly-test-secret-do-not-leak"
        captured_requests: list[tuple[str, dict, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(
                (str(request.url), body, request.headers.get("authorization", ""))
            )
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Senate panel backs transit funding package",
                            "url": "https://reuters.example.com/politics/transit-bill",
                            "content": "Lawmakers voted to advance multi-year rail and water infrastructure grants.",
                            "published_date": "2026-10-12",
                        },
                        {
                            "title": "Malicious pseudo-link",
                            "url": "javascript:alert(1)",
                            "content": "Should be discarded by URL sanitizer.",
                        },
                    ]
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            service = EvidenceService(
                tavily_api_key=secret,
                google_fact_check_api_key="",
                http_client=client,
            )
            result = service.retrieve(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

        self.assertEqual(len(captured_requests), 1)
        req_url, req_body, auth_header = captured_requests[0]
        self.assertEqual(req_url, "https://api.tavily.com/search")
        self.assertEqual(auth_header, f"Bearer {secret}")
        self.assertEqual(req_body["search_depth"], "basic")
        self.assertEqual(req_body["topic"], "news")
        self.assertEqual(req_body["max_results"], 5)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["providers_used"], ["tavily"])
        self.assertEqual(len(result["related_sources"]), 1)
        item = result["related_sources"][0]
        self.assertEqual(item["title"], "Senate panel backs transit funding package")
        self.assertEqual(item["url"], "https://reuters.example.com/politics/transit-bill")
        self.assertEqual(item["domain"], "reuters.example.com")
        self.assertIn("rail and water", item["snippet"])
        self.assertEqual(item["published_date"], "2026-10-12")
        self.assertEqual(result["sources"], result["related_sources"])
        self.assertNotIn(secret, json.dumps(result))

    def test_04_tavily_no_results(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"results": []})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            service = EvidenceService(
                tavily_api_key="tvly-empty-key",
                google_fact_check_api_key="",
                http_client=client,
            )
            result = service.retrieve(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

        self.assertEqual(result["status"], "no_results")
        self.assertEqual(result["providers_used"], ["tavily"])
        self.assertEqual(result["related_sources"], [])
        self.assertEqual(result["fact_checks"], [])

    def test_05_tavily_error_and_timeout_never_leak_key(self) -> None:
        secret = "tvly-super-secret-999"

        def error_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "invalid api key"})

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Timed out", request=request)

        for handler in (error_handler, timeout_handler):
            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                service = EvidenceService(
                    tavily_api_key=secret,
                    google_fact_check_api_key="",
                    http_client=client,
                )
                with self.assertLogs("backend.evidence_service", level=logging.WARNING) as logs:
                    result = service.retrieve(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["related_sources"], [])
            self.assertEqual(result["fact_checks"], [])
            combined_logs = "\n".join(logs.output)
            self.assertNotIn(secret, combined_logs)
            self.assertNotIn(secret, json.dumps(result))

    def test_06_google_fact_check_success_and_error_redaction(self) -> None:
        secret = "gfc-secret-token-123"

        def ok_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.params.get("languageCode"), "en")
            self.assertEqual(request.url.params.get("pageSize"), "5")
            self.assertEqual(request.url.params.get("key"), secret)
            return httpx.Response(
                200,
                json={
                    "claims": [
                        {
                            "text": "Regional infrastructure bill passed committee vote.",
                            "claimant": "News Report",
                            "claimReview": [
                                {
                                    "publisher": {"name": "PolitiFact Example"},
                                    "textualRating": "True",
                                    "url": "https://factcheck.example.org/infra-bill",
                                    "reviewDate": "2026-10-13T00:00:00Z",
                                },
                                {
                                    "publisher": {"name": "Bad Link Review"},
                                    "textualRating": "False",
                                    "url": "ftp://invalid.example.org/item",
                                },
                            ],
                        }
                    ]
                },
            )

        with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
            service = EvidenceService(
                tavily_api_key="",
                google_fact_check_api_key=secret,
                http_client=client,
            )
            result = service.retrieve(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["providers_used"], ["google_fact_check"])
        self.assertEqual(len(result["fact_checks"]), 1)
        fc = result["fact_checks"][0]
        self.assertEqual(fc["publisher"], "PolitiFact Example")
        self.assertEqual(fc["rating"], "True")
        self.assertEqual(fc["url"], "https://factcheck.example.org/infra-bill")
        self.assertEqual(fc["review_date"], "2026-10-13T00:00:00Z")
        self.assertNotIn(secret, json.dumps(result))

        def fail_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"failed calling {request.url}", request=request)

        with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
            service = EvidenceService(
                tavily_api_key="",
                google_fact_check_api_key=secret,
                http_client=client,
            )
            with self.assertLogs("backend.evidence_service", level=logging.WARNING) as logs:
                fail_res = service.retrieve(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

        self.assertEqual(fail_res["status"], "unavailable")
        self.assertNotIn(secret, "\n".join(logs.output))
        self.assertNotIn(secret, json.dumps(fail_res))

    def test_07_flask_endpoints_expose_evidence_output(self) -> None:
        valid_groq = json.dumps(
            {
                "summary": "Committee passed an infrastructure bill.",
                "claims": [
                    {
                        "claim": "Lawmakers approved regional rail maintenance funding",
                        "category": "factual_claim",
                        "verification_note": "Verify committee vote tally.",
                    }
                ],
                "manipulation_signals": [],
                "verification_advice": "Cross-check official legislative vote logs.",
            }
        )
        groq = GroqService(
            api_key="test-key",
            client=_mock_groq_client_returning(valid_groq),
        )

        def mock_handler(request: httpx.Request) -> httpx.Response:
            if "api.tavily.com" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "Congress infrastructure update",
                                "url": "https://apnews.example.com/infra",
                                "content": "Details on the committee rail vote.",
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"claims": []})

        with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
            evidence = EvidenceService(
                tavily_api_key="tvly-flask-test",
                google_fact_check_api_key="gfc-flask-test",
                http_client=client,
            )
            app = create_app(
                ml_service=_StubMLService(),
                groq_service=groq,
                evidence_service=evidence,
            )
            test_client = app.test_client()

            health_res = test_client.get("/health")
            self.assertEqual(health_res.status_code, 200)
            health_data = health_res.get_json()
            self.assertEqual(
                health_data["evidence_retrieval"],
                {
                    "configured": True,
                    "status": "configured",
                    "providers": ["tavily", "google_fact_check"],
                },
            )

            analyze_res = test_client.post(
                "/api/analyze",
                json={"title": SYNTHETIC_REAL_TITLE, "body": SYNTHETIC_REAL_BODY},
            )
            self.assertEqual(analyze_res.status_code, 200)
            payload = analyze_res.get_json()
            ev_out = payload["evidence_retrieval"]
            self.assertEqual(ev_out["status"], "completed")
            self.assertEqual(ev_out["providers_used"], ["tavily", "google_fact_check"])
            self.assertEqual(len(ev_out["related_sources"]), 1)
            self.assertEqual(ev_out["fact_checks"], [])
            self.assertEqual(payload["ml_prediction"]["status"], "completed")
            self.assertEqual(payload["ai_claim_analysis"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
