"""
tests/test_backend.py
--------------------
Phase 4 backend tests using synthetic example articles and mocked Groq responses.
Does NOT call the live Groq API, does NOT modify Phase 3 files or ISOT CSVs.

Run from the project root:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
from groq import APIConnectionError, APIError, AuthenticationError, RateLimitError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app  # noqa: E402
from backend.groq_service import DEFAULT_GROQ_MODEL, DEFAULT_MAX_COMPLETION_TOKENS, GroqService  # noqa: E402
from backend.ml_service import MLService  # noqa: E402

SYNTHETIC_REAL_TITLE = "Senate panel advances quarterly infrastructure funding measure"
SYNTHETIC_REAL_BODY = (
    "WASHINGTON (Reuters) - Lawmakers on Tuesday approved a bipartisan committee bill "
    "to allocate multi-year funding for regional rail maintenance, bridge safety inspections, "
    "and municipal water upgrades across several states, officials said after the vote."
)
SYNTHETIC_FAKE_TITLE = "SHOCKING BOMBSHELL: Secret Plot EXPOSED By Insiders [VIDEO]"
SYNTHETIC_FAKE_BODY = (
    "You won't believe what corrupt insiders are hiding right now! Watch the viral clip "
    "below and share this unbelievable coverup before it gets deleted everywhere! "
    "Featured Image via Getty Images https://example.com/viral-clip"
)


def _mock_groq_client_returning(payload_text: str):
    """Build a minimal fake Groq SDK client returning `payload_text`."""
    message = SimpleNamespace(content=payload_text)
    choice = SimpleNamespace(message=message)
    completion = SimpleNamespace(choices=[choice])

    class FakeCompletions:
        def create(self, **_kwargs):
            return completion

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    return SimpleNamespace(chat=FakeChat())


def _mock_groq_client_raising(exc: Exception):
    class FakeCompletions:
        def create(self, **_kwargs):
            raise exc

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    return SimpleNamespace(chat=FakeChat())


class TestPhase4Backend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.real_ml = MLService()

    def test_01_model_and_vectorizer_load_successfully(self) -> None:
        self.assertTrue(self.real_ml.is_ready)
        self.assertTrue(self.real_ml.model_loaded)
        self.assertTrue(self.real_ml.vectorizer_loaded)
        self.assertTrue(self.real_ml.supports_probabilities)
        self.assertEqual(self.real_ml.classes, ["Fake", "Real"])

    def test_02_health_endpoint_ok_without_secrets_or_paths(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "secret-test-key-should-never-leak"}, clear=False):
            app = create_app(ml_service=self.real_ml, groq_service=GroqService())
            client = app.test_client()
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["status"], "ok")
            self.assertTrue(data["ml_model"]["loaded"])
            self.assertTrue(data["ml_model"]["vectorizer_loaded"])
            self.assertEqual(data["ml_model"]["classes"], ["Fake", "Real"])
            self.assertTrue(data["ai_service"]["configured"])
            self.assertEqual(data["evidence_retrieval"]["status"], "not_configured")
            raw_text = resp.get_data(as_text=True)
            self.assertNotIn("secret-test-key-should-never-leak", raw_text)
            self.assertNotIn("C:\\", raw_text)
            self.assertNotIn("/models/", raw_text)

    def test_03_health_degraded_when_models_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broken_ml = MLService(models_dir=tmp)
            self.assertFalse(broken_ml.is_ready)
            app = create_app(ml_service=broken_ml, groq_service=GroqService(api_key=""))
            resp = app.test_client().get("/health")
            self.assertEqual(resp.status_code, 503)
            data = resp.get_json()
            self.assertEqual(data["status"], "degraded")
            self.assertFalse(data["ml_model"]["loaded"])

    def test_04_dynamic_class_mapping_with_reversed_classes_and_no_proba(self) -> None:
        # Train a tiny LinearSVC in-memory with reversed class order ['Real', 'Fake'] and no predict_proba
        vec = TfidfVectorizer(lowercase=True)
        texts = [
            "committee senate budget legislation officials said tuesday",
            "parliamentary fiscal policy review agency reported wednesday",
            "shocking viral hoax unbelievable outrage secret exposed",
            "bombshell fake conspiracy meltdown watch clip tonight",
        ]
        y = np.array(["Real", "Real", "Fake", "Fake"])
        X = vec.fit_transform(texts)
        svm = LinearSVC(random_state=42).fit(X, y)
        # Force classes_ order check and confirm no predict_proba fabrication
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            joblib.dump(svm, tmp_path / "best_model.pkl")
            joblib.dump(vec, tmp_path / "tfidf_vectorizer.pkl")
            svc = MLService(models_dir=tmp_path)
            self.assertTrue(svc.is_ready)
            self.assertFalse(svc.supports_probabilities)
            self.assertEqual(svc.classes, ["Fake", "Real"])
            res = svc.predict(
                "Senate budget bill",
                "Committee officials said Tuesday the budget legislation passed review.",
            )
            self.assertEqual(res["predicted_label"], "Real")
            self.assertIsNone(res["class_probabilities"])
            self.assertIsNone(res["predicted_class_probability"])

    def test_05_class_mapping_probabilities_sum_to_one_and_match_prediction(self) -> None:
        real_res = self.real_ml.predict(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)
        fake_res = self.real_ml.predict(SYNTHETIC_FAKE_TITLE, SYNTHETIC_FAKE_BODY)
        for res in (real_res, fake_res):
            probs = res["class_probabilities"]
            self.assertIsInstance(probs, dict)
            self.assertEqual(set(probs.keys()), {"Fake", "Real"})
            self.assertAlmostEqual(probs["Fake"] + probs["Real"], 1.0, places=4)
            expected_top = max(probs, key=probs.get)
            self.assertEqual(res["predicted_label"], expected_top)
            self.assertEqual(res["predicted_class_probability"], probs[res["predicted_label"]])

    def test_06_valid_article_with_mocked_groq_success(self) -> None:
        groq_payload = json.dumps(
            {
                "summary": "The article reports that a Senate panel approved infrastructure funding.",
                "claims": [
                    {
                        "claim": "Lawmakers approved a bipartisan committee bill on Tuesday.",
                        "explanation": "Asserts a committee vote occurred on Tuesday.",
                        "category": "factual_claim",
                        "verification_status": "cannot_verify_without_external_evidence",
                        "verification_note": "Requires checking congressional committee records.",
                    }
                ],
                "unsupported_or_suspicious_statements": [],
                "opinions_vs_facts_note": "The text is framed as procedural factual reporting.",
                "verification_limitations": "Language model cannot verify external legislative records.",
            }
        )
        groq_svc = GroqService(
            api_key="dummy-test-key",
            client=_mock_groq_client_returning(groq_payload),
        )
        app = create_app(ml_service=self.real_ml, groq_service=groq_svc)
        resp = app.test_client().post(
            "/api/analyze",
            json={"title": SYNTHETIC_REAL_TITLE, "body": SYNTHETIC_REAL_BODY},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["ml_prediction"]["status"], "completed")
        self.assertEqual(data["ml_prediction"]["classification_scope"], "isot_writing_pattern")
        self.assertEqual(data["ai_claim_analysis"]["status"], "completed")
        self.assertEqual(len(data["ai_claim_analysis"]["claims"]), 1)
        self.assertFalse(data["ai_claim_analysis"]["is_independent_evidence"])
        self.assertEqual(data["evidence_retrieval"]["status"], "not_configured")
        self.assertEqual(data["evidence_retrieval"]["message"], "Evidence retrieval not configured.")
        self.assertEqual(data["evidence_retrieval"]["sources"], [])
        self.assertNotIn("overall_score", data)

    def test_07_empty_request_rejected(self) -> None:
        app = create_app(ml_service=self.real_ml, groq_service=GroqService(api_key=""))
        resp = app.test_client().post("/api/analyze", json={"title": "", "body": "   "})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error"], "validation_error")

    def test_08_missing_body_and_headline_only_rejected(self) -> None:
        app = create_app(ml_service=self.real_ml, groq_service=GroqService(api_key=""))
        client = app.test_client()

        resp_missing = client.post("/api/analyze", json={"title": "Breaking news headline"})
        self.assertEqual(resp_missing.status_code, 400)
        self.assertIn("headline-only", resp_missing.get_json()["message"].lower())

        resp_short = client.post(
            "/api/analyze",
            json={
                "title": "Short post",
                "body": "WASHINGTON (Reuters) - https://example.com/only-boilerplate",
            },
        )
        self.assertEqual(resp_short.status_code, 400)
        self.assertIn("insufficient article body text", resp_short.get_json()["message"].lower())

    def test_09_missing_title_with_valid_body_succeeds_with_warning(self) -> None:
        app = create_app(ml_service=self.real_ml, groq_service=GroqService(api_key=""))
        resp = app.test_client().post("/api/analyze", json={"body": SYNTHETIC_REAL_BODY})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertFalse(data["input"]["title_provided"])
        self.assertTrue(len(data["input"]["warnings"]) >= 1)
        self.assertEqual(data["ml_prediction"]["status"], "completed")

    def test_10_missing_groq_key_still_returns_ml_and_no_fabricated_claims(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            app = create_app(ml_service=self.real_ml, groq_service=GroqService(api_key=""))
            resp = app.test_client().post(
                "/api/analyze",
                json={"title": SYNTHETIC_FAKE_TITLE, "body": SYNTHETIC_FAKE_BODY},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["ml_prediction"]["status"], "completed")
            self.assertEqual(data["ai_claim_analysis"]["status"], "unavailable")
            self.assertEqual(data["ai_claim_analysis"]["reason"], "missing_api_key")
            self.assertEqual(data["ai_claim_analysis"]["claims"], [])
            self.assertEqual(data["evidence_retrieval"]["status"], "not_configured")

    def test_11_groq_failures_and_invalid_responses_gracefully_degrade(self) -> None:
        dummy_request = SimpleNamespace(url="https://api.groq.com/openai/v1/chat/completions", headers={})
        dummy_response = SimpleNamespace(status_code=429, headers={}, request=dummy_request, text="err")
        failures = [
            (
                RateLimitError("rate limit", response=dummy_response, body=None),
                "rate_limited",
            ),
            (
                APIConnectionError(request=dummy_request),
                "network_error",
            ),
            (
                AuthenticationError(
                    "invalid key sk-secret-123",
                    response=SimpleNamespace(status_code=401, headers={}, request=dummy_request, text="err"),
                    body=None,
                ),
                "authentication_error",
            ),
        ]
        for exc, expected_reason in failures:
            groq_svc = GroqService(api_key="dummy-key", client=_mock_groq_client_raising(exc))
            app = create_app(ml_service=self.real_ml, groq_service=groq_svc)
            resp = app.test_client().post(
                "/api/analyze",
                json={"title": SYNTHETIC_REAL_TITLE, "body": SYNTHETIC_REAL_BODY},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["ml_prediction"]["status"], "completed")
            self.assertEqual(data["ai_claim_analysis"]["status"], "unavailable")
            self.assertEqual(data["ai_claim_analysis"]["reason"], expected_reason)
            self.assertNotIn("sk-secret-123", resp.get_data(as_text=True))

        # Invalid JSON returned by Groq
        groq_bad = GroqService(
            api_key="dummy-key",
            client=_mock_groq_client_returning("not valid json {{{"),
        )
        app_bad = create_app(ml_service=self.real_ml, groq_service=groq_bad)
        resp_bad = app_bad.test_client().post(
            "/api/analyze",
            json={"title": SYNTHETIC_REAL_TITLE, "body": SYNTHETIC_REAL_BODY},
        )
        self.assertEqual(resp_bad.status_code, 200)
        self.assertEqual(resp_bad.get_json()["ai_claim_analysis"]["reason"], "invalid_response")

    def test_12_invalid_json_and_wrong_types_rejected(self) -> None:
        app = create_app(ml_service=self.real_ml, groq_service=GroqService(api_key=""))
        client = app.test_client()

        resp_raw = client.post("/api/analyze", data="not-json", content_type="application/json")
        self.assertEqual(resp_raw.status_code, 400)

        resp_text = client.post("/api/analyze", data="hello", content_type="text/plain")
        self.assertEqual(resp_text.status_code, 400)

        resp_list = client.post("/api/analyze", json=["not", "an", "object"])
        self.assertEqual(resp_list.status_code, 400)

        resp_types = client.post("/api/analyze", json={"title": 123, "body": ["invalid"]})
        self.assertEqual(resp_types.status_code, 400)

    def test_13_cors_only_allows_configured_origins(self) -> None:
        app = create_app(
            ml_service=self.real_ml,
            groq_service=GroqService(api_key=""),
            allowed_origins=["http://localhost:5173"],
        )
        client = app.test_client()

        allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(allowed.headers.get("Access-Control-Allow-Origin"), "http://localhost:5173")

        disallowed = client.get("/health", headers={"Origin": "https://evil.example.com"})
        self.assertIsNone(disallowed.headers.get("Access-Control-Allow-Origin"))

    def test_14_groq_default_model_and_gpt_oss_payload_parameters(self) -> None:
        self.assertEqual(DEFAULT_GROQ_MODEL, "openai/gpt-oss-120b")
        self.assertGreaterEqual(DEFAULT_MAX_COMPLETION_TOKENS, 1500)

        captured_kwargs = {}
        sample_json = json.dumps(
            {
                "summary": "Summary text.",
                "claims": [],
                "unsupported_or_suspicious_statements": [],
                "opinions_vs_facts_note": "Factual reporting.",
                "verification_limitations": "Requires external evidence.",
            }
        )
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{sample_json}\n```"))])

        class CapturingCompletions:
            def create(self, **kwargs):
                captured_kwargs.update(kwargs)
                return completion

        client = SimpleNamespace(chat=SimpleNamespace(completions=CapturingCompletions()))
        with patch.dict(os.environ, {"GROQ_MODEL": ""}, clear=False):
            svc = GroqService(api_key="dummy-test-key", model="openai/gpt-oss-120b", client=client)
            res = svc.analyze_article(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

        self.assertEqual(res["status"], "completed")
        self.assertEqual(captured_kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(captured_kwargs["reasoning_effort"], "low")
        self.assertGreaterEqual(captured_kwargs["max_completion_tokens"], 1500)
        self.assertEqual(captured_kwargs["response_format"], {"type": "json_object"})

    def test_15_groq_upstream_error_logs_status_without_api_key(self) -> None:
        dummy_request = SimpleNamespace(url="https://api.groq.com/openai/v1/chat/completions", headers={})
        dummy_response = SimpleNamespace(status_code=403, headers={}, request=dummy_request, text="forbidden")
        err = APIError("Enterprise only for gsk_supersecretkey", request=dummy_request, body=None)
        err.status_code = 403

        svc = GroqService(
            api_key="gsk_supersecretkey",
            model="openai/gpt-oss-120b",
            client=_mock_groq_client_raising(err),
        )
        with self.assertLogs("backend.groq_service", level="WARNING") as logs:
            res = svc.analyze_article(SYNTHETIC_REAL_TITLE, SYNTHETIC_REAL_BODY)

        self.assertEqual(res["status"], "unavailable")
        self.assertEqual(res["reason"], "api_error")
        joined = "\n".join(logs.output)
        self.assertIn("status_code=403", joined)
        self.assertIn("APIError", joined)
        self.assertNotIn("gsk_supersecretkey", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
