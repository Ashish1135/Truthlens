"""
backend/app.py
--------------
TruthLens AI Phase 4 Flask REST API.
Loads the Phase 3 ML model and TF-IDF vectorizer once at startup, validates
incoming articles, integrates Groq AI claim analysis, and returns separated
ML, AI, and evidence-retrieval outputs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_ASSETS = {"styles.css", "app.js", "config.js"}
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.groq_service import GroqService  # noqa: E402
from backend.ml_service import MIN_BODY_CHARS, MLService  # noqa: E402

DEFAULT_MAX_CONTENT_LENGTH = 1_048_576  # 1 MB
DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _parse_allowed_origins(raw: str | None) -> list[str]:
    if not raw:
        origins = list(DEFAULT_ALLOWED_ORIGINS)
    else:
        origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
        if not origins:
            origins = list(DEFAULT_ALLOWED_ORIGINS)
    render_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if render_url and render_url != "*" and render_url not in origins:
        origins.append(render_url)
    return origins


def _validate_article_payload(payload: Any, ml_service: MLService) -> tuple[dict[str, Any] | None, tuple[dict[str, Any], int] | None]:
    if not isinstance(payload, dict):
        return None, (
            {
                "error": "validation_error",
                "message": "Request body must be a valid JSON object.",
            },
            400,
        )

    raw_title = payload.get("title", "")
    raw_body = payload.get("body", "")

    if raw_title is None:
        raw_title = ""
    if raw_body is None:
        raw_body = ""

    if not isinstance(raw_title, str) or not isinstance(raw_body, str):
        return None, (
            {
                "error": "validation_error",
                "message": "Both 'title' and 'body' must be strings.",
            },
            400,
        )

    title = raw_title.strip()
    body = raw_body.strip()

    if not title and not body:
        return None, (
            {
                "error": "validation_error",
                "message": "Empty submission. Provide an article title and body to analyze.",
            },
            400,
        )

    if not body:
        return None, (
            {
                "error": "validation_error",
                "message": (
                    "Article body is missing (headline-only input). TruthLens requires "
                    f"at least {MIN_BODY_CHARS} cleaned characters of body text and will "
                    "not pretend to analyze a headline alone."
                ),
            },
            400,
        )

    prep = ml_service.preprocess(title, body)
    if prep["clean_body_chars"] < MIN_BODY_CHARS:
        return None, (
            {
                "error": "validation_error",
                "message": (
                    f"Insufficient article body text: cleaned body has "
                    f"{prep['clean_body_chars']} characters (minimum required is "
                    f"{MIN_BODY_CHARS} characters). Provide a fuller article body."
                ),
            },
            400,
        )

    warnings: list[str] = []
    if not prep["clean_title"]:
        warnings.append("Title was not provided; analysis used article body only.")

    return {
        "title": title,
        "body": body,
        "clean_body_chars": prep["clean_body_chars"],
        "title_provided": bool(prep["clean_title"]),
        "warnings": warnings,
    }, None


def create_app(
    ml_service: MLService | None = None,
    groq_service: GroqService | None = None,
    allowed_origins: list[str] | None = None,
) -> Flask:
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    app.config["PROPAGATE_EXCEPTIONS"] = False
    try:
        max_bytes = int(os.environ.get("MAX_CONTENT_LENGTH_BYTES", DEFAULT_MAX_CONTENT_LENGTH))
    except ValueError:
        max_bytes = DEFAULT_MAX_CONTENT_LENGTH
    app.config["MAX_CONTENT_LENGTH"] = max_bytes

    origins = allowed_origins if allowed_origins is not None else _parse_allowed_origins(
        os.environ.get("ALLOWED_ORIGINS")
    )
    CORS(
        app,
        resources={
            r"/health": {"origins": origins, "methods": ["GET", "OPTIONS"]},
            r"/api/*": {"origins": origins, "methods": ["POST", "OPTIONS"]},
        },
    )

    ml = ml_service if ml_service is not None else MLService()
    groq = groq_service if groq_service is not None else GroqService()
    app.extensions["ml_service"] = ml
    app.extensions["groq_service"] = groq

    @app.get("/")
    def index():
        if not (FRONTEND_DIR / "index.html").exists():
            return jsonify({"error": "not_found", "message": "Dashboard not found."}), 404
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/<path:filename>")
    def frontend_asset(filename: str):
        if filename in FRONTEND_ASSETS and (FRONTEND_DIR / filename).exists():
            return send_from_directory(FRONTEND_DIR, filename)
        return jsonify({"error": "not_found", "message": "Endpoint not found."}), 404

    @app.get("/health")
    def health():
        ml_status = ml.health_summary()
        ok = ml.is_ready
        return (
            jsonify(
                {
                    "status": "ok" if ok else "degraded",
                    "service": "TruthLens AI Backend",
                    "ml_model": ml_status,
                    "ai_service": {
                        "provider": "groq",
                        "configured": groq.is_configured,
                    },
                    "evidence_retrieval": {
                        "status": "not_configured",
                    },
                }
            ),
            200 if ok else 503,
        )

    @app.post("/api/analyze")
    def analyze():
        if not request.is_json:
            return (
                jsonify(
                    {
                        "error": "validation_error",
                        "message": "Content-Type must be application/json with a valid JSON object.",
                    }
                ),
                400,
            )

        payload = request.get_json(silent=True)
        if payload is None:
            return (
                jsonify(
                    {
                        "error": "validation_error",
                        "message": "Malformed JSON payload.",
                    }
                ),
                400,
            )

        validated, err = _validate_article_payload(payload, ml)
        if err is not None:
            body_err, status_code = err
            return jsonify(body_err), status_code

        if not ml.is_ready:
            return (
                jsonify(
                    {
                        "error": "service_unavailable",
                        "message": "ML model or vectorizer is not loaded.",
                    }
                ),
                503,
            )

        ml_result = ml.predict(validated["title"], validated["body"])
        ai_result = groq.analyze_article(validated["title"], validated["body"])

        return (
            jsonify(
                {
                    "status": "ok",
                    "input": {
                        "title_provided": validated["title_provided"],
                        "body_chars_raw": len(validated["body"]),
                        "body_chars_cleaned": validated["clean_body_chars"],
                        "warnings": validated["warnings"],
                    },
                    "ml_prediction": ml_result,
                    "ai_claim_analysis": ai_result,
                    "evidence_retrieval": {
                        "status": "not_configured",
                        "message": "Evidence retrieval not configured.",
                        "sources": [],
                        "note": (
                            "No external fact-checking database or web search retrieval is "
                            "connected. Neither the ML writing-pattern prediction nor the "
                            "Groq language-model response constitutes independent evidence."
                        ),
                    },
                }
            ),
            200,
        )

    @app.errorhandler(400)
    def handle_bad_request(_err):
        return jsonify({"error": "bad_request", "message": "Invalid request."}), 400

    @app.errorhandler(404)
    def handle_not_found(_err):
        return jsonify({"error": "not_found", "message": "Endpoint not found."}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return jsonify({"error": "method_not_allowed", "message": "HTTP method not allowed."}), 405

    @app.errorhandler(RequestEntityTooLarge)
    @app.errorhandler(413)
    def handle_payload_too_large(_err):
        return (
            jsonify(
                {
                    "error": "payload_too_large",
                    "message": "Request payload exceeds the maximum allowed size.",
                }
            ),
            413,
        )

    @app.errorhandler(500)
    def handle_internal_error(_err):
        return (
            jsonify(
                {
                    "error": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                }
            ),
            500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
