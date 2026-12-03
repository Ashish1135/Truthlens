"""
backend/evidence_service.py
---------------------------
External evidence retrieval service (Output 3 of 3) using `httpx`.
Supports two independently optional providers configured via environment variables:
  - TAVILY_API_KEY (Tavily Search API)
  - GOOGLE_FACT_CHECK_API_KEY (Google Fact Check Tools API)

Never fabricates citations, URLs, or verdicts, and never logs API keys.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
GOOGLE_FACT_CHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
REQUEST_TIMEOUT_SECONDS = 10.0
MAX_QUERY_CHARS = 180
MAX_RESULTS_PER_PROVIDER = 5


def _safe_http_url(raw_url: Any) -> str | None:
    """Return stripped URL only if it is a valid http:// or https:// URL."""
    if not isinstance(raw_url, str):
        return None
    candidate = raw_url.strip()
    if not candidate:
        return None
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return candidate


def _truncate_query(text: str, max_chars: int = MAX_QUERY_CHARS) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > 40:
        cut = cut[:last_space]
    return cut.strip(" ,.;:-")


def build_search_query(
    title: str,
    body: str,
    groq_claims: list[dict[str, Any]] | None = None,
) -> str:
    """Construct a concise search query (<= 180 chars) from headline and/or top Groq claims,
    falling back to the leading article sentence when needed."""
    clean_title = re.sub(r"\s+", " ", str(title or "")).strip()

    factual_claims: list[str] = []
    if isinstance(groq_claims, list):
        for item in groq_claims:
            if not isinstance(item, dict):
                continue
            if item.get("category") == "factual_claim":
                c_text = re.sub(r"\s+", " ", str(item.get("claim") or "")).strip()
                if c_text:
                    factual_claims.append(c_text)
        if not factual_claims:
            for item in groq_claims:
                if not isinstance(item, dict):
                    continue
                c_text = re.sub(r"\s+", " ", str(item.get("claim") or "")).strip()
                if c_text:
                    factual_claims.append(c_text)

    if clean_title and factual_claims:
        if len(clean_title) < 90:
            return _truncate_query(f"{clean_title} {factual_claims[0]}")
        return _truncate_query(clean_title)

    if clean_title:
        return _truncate_query(clean_title)

    if factual_claims:
        combined = " ".join(factual_claims[:2])
        return _truncate_query(combined)

    clean_body = re.sub(r"\s+", " ", str(body or "")).strip()
    if not clean_body:
        return ""
    first_sentence = re.split(r"(?<=[.!?])\s+", clean_body, maxsplit=1)[0]
    return _truncate_query(first_sentence or clean_body)


class EvidenceService:
    """Optional external evidence retrieval using Tavily and/or Google Fact Check."""

    def __init__(
        self,
        tavily_api_key: str | None = None,
        google_fact_check_api_key: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        env_tavily = os.environ.get("TAVILY_API_KEY", "").strip()
        env_google = os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "").strip()
        self._tavily_key = (
            tavily_api_key if tavily_api_key is not None else env_tavily
        ).strip()
        self._google_key = (
            google_fact_check_api_key if google_fact_check_api_key is not None else env_google
        ).strip()
        self._http_client = http_client

    @property
    def active_providers(self) -> list[str]:
        providers: list[str] = []
        if self._tavily_key:
            providers.append("tavily")
        if self._google_key:
            providers.append("google_fact_check")
        return providers

    @property
    def is_configured(self) -> bool:
        return bool(self.active_providers)

    def health_summary(self) -> dict[str, Any]:
        """Return safe status without exposing API keys."""
        providers = self.active_providers
        return {
            "configured": bool(providers),
            "status": "configured" if providers else "not_configured",
            "providers": providers,
        }

    def _request_json(
        self,
        method: str,
        url: str,
        provider_name: str,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """Execute an HTTP request safely without ever logging query keys or headers."""
        try:
            if self._http_client is not None:
                resp = self._http_client.request(
                    method, url, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs
                )
            else:
                with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
                    resp = client.request(method, url, **kwargs)

            if resp.status_code >= 400:
                logger.warning(
                    "Evidence provider error: provider=%s status_code=%s",
                    provider_name,
                    resp.status_code,
                )
                return None

            data = resp.json()
            if not isinstance(data, dict):
                logger.warning(
                    "Evidence provider returned non-object JSON: provider=%s",
                    provider_name,
                )
                return None
            return data
        except httpx.TimeoutException as exc:
            logger.warning(
                "Evidence provider timeout: provider=%s error_type=%s",
                provider_name,
                type(exc).__name__,
            )
            return None
        except httpx.HTTPError as exc:
            logger.warning(
                "Evidence provider HTTP error: provider=%s error_type=%s",
                provider_name,
                type(exc).__name__,
            )
            return None
        except (ValueError, TypeError) as exc:
            logger.warning(
                "Evidence provider parse error: provider=%s error_type=%s",
                provider_name,
                type(exc).__name__,
            )
            return None

    def _search_tavily(self, query: str) -> tuple[bool, list[dict[str, Any]]]:
        data = self._request_json(
            "POST",
            TAVILY_SEARCH_URL,
            "tavily",
            headers={
                "Authorization": f"Bearer {self._tavily_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "search_depth": "basic",
                "topic": "news",
                "max_results": MAX_RESULTS_PER_PROVIDER,
            },
        )
        if data is None:
            return False, []

        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            return True, []

        items: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for entry in raw_results[:MAX_RESULTS_PER_PROVIDER]:
            if not isinstance(entry, dict):
                continue
            url = _safe_http_url(entry.get("url"))
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            domain = urlparse(url).netloc.lower()
            title = str(entry.get("title") or domain).strip()
            snippet = re.sub(r"\s+", " ", str(entry.get("content") or "")).strip()[:400]
            published_date = str(entry.get("published_date") or "").strip() or None
            items.append(
                {
                    "title": title,
                    "url": url,
                    "domain": domain,
                    "snippet": snippet,
                    "published_date": published_date,
                }
            )
        return True, items

    def _search_google_fact_check(self, query: str) -> tuple[bool, list[dict[str, Any]]]:
        data = self._request_json(
            "GET",
            GOOGLE_FACT_CHECK_URL,
            "google_fact_check",
            params={
                "query": query,
                "languageCode": "en",
                "pageSize": MAX_RESULTS_PER_PROVIDER,
                "key": self._google_key,
            },
        )
        if data is None:
            return False, []

        raw_claims = data.get("claims")
        if not isinstance(raw_claims, list):
            return True, []

        reviews: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for claim_obj in raw_claims[:MAX_RESULTS_PER_PROVIDER]:
            if not isinstance(claim_obj, dict):
                continue
            claim_text = str(claim_obj.get("text") or "").strip()
            claimant = str(claim_obj.get("claimant") or "").strip() or None
            claim_reviews = claim_obj.get("claimReview")
            if not isinstance(claim_reviews, list):
                continue
            for rev in claim_reviews:
                if not isinstance(rev, dict):
                    continue
                url = _safe_http_url(rev.get("url"))
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                pub_obj = rev.get("publisher") if isinstance(rev.get("publisher"), dict) else {}
                publisher = str(pub_obj.get("name") or pub_obj.get("site") or "").strip() or None
                rating = str(rev.get("textualRating") or "").strip() or None
                review_date = str(rev.get("reviewDate") or "").strip() or None
                reviews.append(
                    {
                        "claim_text": claim_text,
                        "claimant": claimant,
                        "publisher": publisher,
                        "rating": rating,
                        "url": url,
                        "review_date": review_date,
                    }
                )
                break
        return True, reviews

    def retrieve(
        self,
        title: str,
        body: str,
        groq_claims: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Retrieve external fact checks and/or related news coverage."""
        providers = self.active_providers
        if not providers:
            return {
                "status": "not_configured",
                "configured": False,
                "providers": [],
                "providers_used": [],
                "query_used": None,
                "message": "Evidence retrieval not configured.",
                "fact_checks": [],
                "related_sources": [],
                "sources": [],
                "note": (
                    "No external fact-checking database or web search retrieval is "
                    "configured. Neither the ML writing-pattern prediction nor the "
                    "Groq language-model response constitutes independent evidence."
                ),
            }

        query = build_search_query(title, body, groq_claims=groq_claims)
        if not query:
            return {
                "status": "no_results",
                "configured": True,
                "providers": providers,
                "providers_used": [],
                "query_used": "",
                "message": "No searchable query could be constructed from the submitted text.",
                "fact_checks": [],
                "related_sources": [],
                "sources": [],
                "note": (
                    "External evidence retrieval returned no matches. Outputs 1, 2, and 3 "
                    "remain independent."
                ),
            }

        providers_used: list[str] = []
        any_succeeded = False
        fact_checks: list[dict[str, Any]] = []
        related_sources: list[dict[str, Any]] = []

        if self._tavily_key:
            ok, tavily_items = self._search_tavily(query)
            if ok:
                any_succeeded = True
                providers_used.append("tavily")
                related_sources.extend(tavily_items)

        if self._google_key:
            ok, fc_items = self._search_google_fact_check(query)
            if ok:
                any_succeeded = True
                providers_used.append("google_fact_check")
                fact_checks.extend(fc_items)

        if not any_succeeded:
            return {
                "status": "unavailable",
                "configured": True,
                "providers": providers,
                "providers_used": [],
                "query_used": query,
                "message": (
                    "External evidence retrieval failed or timed out upstream. "
                    "ML and AI claim outputs remain available."
                ),
                "fact_checks": [],
                "related_sources": [],
                "sources": [],
                "note": (
                    "External retrieval could not be completed. No fallback sources or "
                    "citations were generated."
                ),
            }

        if not fact_checks and not related_sources:
            return {
                "status": "no_results",
                "configured": True,
                "providers": providers,
                "providers_used": providers_used,
                "query_used": query,
                "message": "No matching fact-check reviews or related news articles were found.",
                "fact_checks": [],
                "related_sources": [],
                "sources": [],
                "note": (
                    "Zero external matches found; absence of search matches does not "
                    "prove a claim is true or false, and TruthLens never fabricates sources."
                ),
            }

        return {
            "status": "completed",
            "configured": True,
            "providers": providers,
            "providers_used": providers_used,
            "query_used": query,
            "message": "External evidence sources retrieved for human verification.",
            "fact_checks": fact_checks,
            "related_sources": related_sources,
            "sources": related_sources,
            "note": (
                "External sources are retrieved for human verification; presence of related "
                "coverage does not automatically prove or disprove a claim. Outputs 1, 2, "
                "and 3 remain separate."
            ),
        }
