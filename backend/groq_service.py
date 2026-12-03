"""
backend/groq_service.py
-----------------------
Groq AI claim-analysis service using the official `groq` Python SDK.
Never hardcodes API keys, never fabricates citations/evidence, and degrades
gracefully when GROQ_API_KEY is missing or the API fails.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from groq import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_COMPLETION_TOKENS = 2048
MAX_ANALYSIS_BODY_CHARS = 12000
REQUEST_TIMEOUT_SECONDS = 25.0

_SYSTEM_PROMPT = """You are an analytical assistant for TruthLens AI.
Your job is to inspect a submitted news article text and help a reader understand what claims it makes, without pretending to have live web search or external fact-checking evidence.

Strict rules:
1. Identify potentially checkable factual claims present in the submitted article.
2. Explain each claim in clear, plain language.
3. Distinguish factual claims from opinions, speculation, or value judgments.
4. Identify suspicious, sensational, exaggerated, or unsupported statements within the text itself.
5. Clearly state that you cannot independently verify claims without external evidence.
6. NEVER invent sources, URLs, publications, dates, statistics, or citations. If something is not verified, say so explicitly.

Return ONLY a valid JSON object with this exact schema:
{
  "summary": "Brief neutral summary of what the article states (2-3 sentences).",
  "claims": [
    {
      "claim": "Specific claim quoted or paraphrased from the article.",
      "explanation": "Plain-language explanation of what this claim asserts.",
      "category": "factual_claim" | "opinion_or_analysis" | "mixed",
      "verification_status": "cannot_verify_without_external_evidence",
      "verification_note": "Why this would need external evidence to verify."
    }
  ],
  "unsupported_or_suspicious_statements": [
    {
      "statement": "Statement from the article that appears unsupported, sensational, or unattributed.",
      "reason": "Brief explanation of why it is flagged."
    }
  ],
  "opinions_vs_facts_note": "Short explanation separating factual assertions from opinions/rhetoric in this article.",
  "verification_limitations": "Clear note stating which claims cannot be verified by a language model alone."
}"""


def _extract_status_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    resp = getattr(exc, "response", None)
    resp_code = getattr(resp, "status_code", None)
    return resp_code if isinstance(resp_code, int) else None


def _log_upstream_error(reason: str, exc: Exception, model: str) -> None:
    status_code = _extract_status_code(exc)
    logger.warning(
        "Groq AI error: reason=%s error_type=%s status_code=%s model=%s",
        reason,
        type(exc).__name__,
        status_code,
        model,
    )


def _parse_json_object(raw_content: str) -> dict[str, Any]:
    text = raw_content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Groq response JSON is not an object.")
    return parsed


def _unavailable_response(reason: str, message: str, model: str | None = None) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "message": message,
        "model": model,
        "summary": None,
        "claims": [],
        "unsupported_or_suspicious_statements": [],
        "opinions_vs_facts_note": None,
        "verification_limitations": (
            "Groq AI claim analysis could not be completed. No fallback claims or "
            "confidence scores were generated."
        ),
        "is_independent_evidence": False,
    }


def _coerce_claims(raw_claims: Any) -> list[dict[str, str]]:
    if not isinstance(raw_claims, list):
        return []
    allowed_categories = {"factual_claim", "opinion_or_analysis", "mixed"}
    cleaned: list[dict[str, str]] = []
    for item in raw_claims[:10]:
        if not isinstance(item, dict):
            continue
        claim_text = str(item.get("claim") or "").strip()
        if not claim_text:
            continue
        cat = str(item.get("category") or "factual_claim").strip()
        if cat not in allowed_categories:
            cat = "factual_claim"
        cleaned.append(
            {
                "claim": claim_text,
                "explanation": str(item.get("explanation") or "").strip(),
                "category": cat,
                "verification_status": "cannot_verify_without_external_evidence",
                "verification_note": str(
                    item.get("verification_note")
                    or "Cannot be verified by the language model without external sources."
                ).strip(),
            }
        )
    return cleaned


def _coerce_suspicious(raw_items: Any) -> list[dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    cleaned: list[dict[str, str]] = []
    for item in raw_items[:10]:
        if not isinstance(item, dict):
            continue
        statement = str(item.get("statement") or "").strip()
        if not statement:
            continue
        cleaned.append(
            {
                "statement": statement,
                "reason": str(item.get("reason") or "").strip(),
            }
        )
    return cleaned


class GroqService:
    """Client wrapper for Groq AI claim analysis."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any = None,
    ) -> None:
        env_key = os.environ.get("GROQ_API_KEY", "").strip()
        self._api_key = (api_key if api_key is not None else env_key).strip()
        env_model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
        self.model = (model if model is not None else env_model) or DEFAULT_GROQ_MODEL
        self._client = client

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key) or self._client is not None

    def _get_client(self) -> Groq:
        if self._client is None:
            self._client = Groq(api_key=self._api_key, timeout=REQUEST_TIMEOUT_SECONDS)
        return self._client

    def analyze_article(self, title: str, body: str) -> dict[str, Any]:
        """Analyze checkable claims and rhetoric using Groq AI."""
        if not self.is_configured:
            return _unavailable_response(
                reason="missing_api_key",
                message=(
                    "Groq AI claim analysis is unavailable because GROQ_API_KEY is not "
                    "configured on the server."
                ),
            )

        trimmed_title = title.strip()
        trimmed_body = body.strip()
        truncated = False
        if len(trimmed_body) > MAX_ANALYSIS_BODY_CHARS:
            trimmed_body = trimmed_body[:MAX_ANALYSIS_BODY_CHARS]
            truncated = True

        user_prompt = (
            f"Article Title: {trimmed_title or '(No title provided)'}\n\n"
            f"Article Body:\n{trimmed_body}"
        )
        if truncated:
            user_prompt += "\n\n[Note: Article body truncated to 12,000 characters for analysis.]"

        try:
            client = self._get_client()
            request_kwargs: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.1,
                "max_completion_tokens": DEFAULT_MAX_COMPLETION_TOKENS,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.model.startswith("openai/gpt-oss-"):
                request_kwargs["reasoning_effort"] = "low"

            completion = client.chat.completions.create(**request_kwargs)
            choice = completion.choices[0] if completion.choices else None
            content = choice.message.content if choice and choice.message else None
            if not content or not isinstance(content, str):
                finish_reason = getattr(choice, "finish_reason", None)
                logger.warning(
                    "Groq AI returned empty content: model=%s finish_reason=%s",
                    self.model,
                    finish_reason,
                )
                return _unavailable_response(
                    reason="invalid_response",
                    message="Groq AI returned an empty response.",
                    model=self.model,
                )
            parsed = _parse_json_object(content)
        except AuthenticationError as exc:
            _log_upstream_error("authentication_error", exc, self.model)
            return _unavailable_response(
                reason="authentication_error",
                message="Groq AI authentication failed. Check server API key configuration.",
                model=self.model,
            )
        except RateLimitError as exc:
            _log_upstream_error("rate_limited", exc, self.model)
            return _unavailable_response(
                reason="rate_limited",
                message="Groq AI rate limit reached. Try again shortly; ML analysis is still available.",
                model=self.model,
            )
        except (APITimeoutError, APIConnectionError) as exc:
            _log_upstream_error("network_error", exc, self.model)
            return _unavailable_response(
                reason="network_error",
                message="Unable to reach Groq AI service due to a network or timeout error.",
                model=self.model,
            )
        except APIError as exc:
            _log_upstream_error("api_error", exc, self.model)
            return _unavailable_response(
                reason="api_error",
                message="Groq AI returned an upstream API error.",
                model=self.model,
            )
        except (json.JSONDecodeError, TypeError, ValueError, IndexError, AttributeError) as exc:
            _log_upstream_error("invalid_response", exc, self.model)
            return _unavailable_response(
                reason="invalid_response",
                message="Groq AI returned an unparsable response format.",
                model=self.model,
            )
        except Exception as exc:
            _log_upstream_error("unavailable", exc, self.model)
            return _unavailable_response(
                reason="unavailable",
                message="Groq AI claim analysis failed unexpectedly.",
                model=self.model,
            )

        return {
            "status": "completed",
            "reason": None,
            "message": "Claim analysis generated by Groq AI (language-model analysis, not independent verification).",
            "model": self.model,
            "truncated": truncated,
            "summary": str(parsed.get("summary") or "").strip() or None,
            "claims": _coerce_claims(parsed.get("claims")),
            "unsupported_or_suspicious_statements": _coerce_suspicious(
                parsed.get("unsupported_or_suspicious_statements")
            ),
            "opinions_vs_facts_note": str(parsed.get("opinions_vs_facts_note") or "").strip() or None,
            "verification_limitations": str(
                parsed.get("verification_limitations")
                or "This language-model analysis cannot independently verify facts without external evidence."
            ).strip(),
            "is_independent_evidence": False,
        }
