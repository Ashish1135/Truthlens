/**
 * TruthLens AI — On-Demand Content Extraction Script (Manifest V3)
 * Executed only when the user opens the popup (via activeTab + scripting).
 * Never collects browsing history, never bypasses paywalls/CAPTCHAs/login gates,
 * and never sends webpage content automatically.
 */
(() => {
  "use strict";

  const EXCLUDED_SELECTOR = [
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "script",
    "style",
    "noscript",
    "iframe",
    "svg",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[role='complementary']",
    "[aria-hidden='true']",
    ".nav",
    ".navbar",
    ".menu",
    ".sidebar",
    ".footer",
    ".header",
    ".comments",
    "#comments",
    ".comment-section",
    ".ad",
    ".ads",
    ".advertisement",
    ".promo",
    ".newsletter",
    ".related-articles",
    ".related-topics",
    "[class*='related-topic']",
    "[class*='related-stories']",
    ".share-buttons",
    ".social-share",
    ".most-popular",
    "[class*='most-popular']",
    "[class*='taboola']",
    "[class*='outbrain']",
    "[class*='sponsored']",
  ].join(",");

  const NON_HEADLINE_CONTAINER_SELECTOR = [
    "nav",
    "footer",
    "aside",
    "[role='navigation']",
    "[role='contentinfo']",
    "[role='complementary']",
    ".nav",
    ".navbar",
    ".menu",
    ".sidebar",
    ".footer",
    ".comments",
    "#comments",
    ".related-articles",
    ".related-topics",
    "[class*='related-topic']",
    "[class*='related-stories']",
    ".most-popular",
    "[class*='most-popular']",
    "[class*='taboola']",
    "[class*='outbrain']",
    "[class*='sponsored']",
  ].join(",");

  const MIN_CANDIDATE_CHARS = 120;
  const MIN_SINGLE_PARAGRAPH_CHARS = 200;
  const MIN_LISTING_HEADLINE_CHARS = 20;
  const MIN_LISTING_HEADLINE_WORDS = 4;

  const IGNORED_HEADINGS = new Set([
    "related topics",
    "related stories",
    "related articles",
    "related news",
    "more from the hindu",
    "most popular",
    "trending now",
    "latest news",
    "read more",
    "also read",
    "comments",
    "advertisement",
    "sponsored",
  ]);

  function cleanSpace(text) {
    return String(text || "").replace(/\s+/g, " ").trim();
  }

  function isIgnoredHeading(text) {
    const normalized = cleanSpace(text).toLowerCase().replace(/[:|]+$/g, "").trim();
    if (!normalized) return true;
    return IGNORED_HEADINGS.has(normalized);
  }

  function getMetaContent(doc, selector) {
    const el = doc.querySelector(selector);
    return el ? cleanSpace(el.getAttribute("content") || "") : "";
  }

  function extractHeadlineFromJsonLdNode(node) {
    if (!node || typeof node !== "object") return "";
    if (Array.isArray(node)) {
      for (const item of node) {
        const found = extractHeadlineFromJsonLdNode(item);
        if (found) return found;
      }
      return "";
    }
    if (typeof node.headline === "string") {
      const candidate = cleanSpace(node.headline);
      if (candidate && !isIgnoredHeading(candidate)) return candidate;
    }
    if (Array.isArray(node["@graph"])) {
      const found = extractHeadlineFromJsonLdNode(node["@graph"]);
      if (found) return found;
    }
    return "";
  }

  function getJsonLdHeadline(doc) {
    const scripts = doc.querySelectorAll("script[type='application/ld+json']");
    for (const script of scripts) {
      const raw = script.textContent || "";
      if (!raw.trim()) continue;
      try {
        const parsed = JSON.parse(raw);
        const found = extractHeadlineFromJsonLdNode(parsed);
        if (found) return found;
      } catch (_) {
        // Ignore malformed JSON-LD blocks
      }
    }
    return "";
  }

  function getBestPageHeadline(doc) {
    const h1Nodes = doc.querySelectorAll("article h1, main h1, .art h1, h1");
    for (const h1 of h1Nodes) {
      if (h1.closest(NON_HEADLINE_CONTAINER_SELECTOR)) continue;
      const text = cleanSpace(h1.innerText || h1.textContent);
      if (text && !isIgnoredHeading(text)) return text;
    }
    const jsonLdHeadline = getJsonLdHeadline(doc);
    if (jsonLdHeadline) return jsonLdHeadline;
    const ogTitle = getMetaContent(doc, "meta[property='og:title']");
    if (ogTitle && !isIgnoredHeading(ogTitle)) return ogTitle;
    const twitterTitle = getMetaContent(doc, "meta[name='twitter:title']");
    if (twitterTitle && !isIgnoredHeading(twitterTitle)) return twitterTitle;
    const title = cleanSpace(doc.title || "");
    return isIgnoredHeading(title) ? "" : title;
  }

  function isExcludedNode(node) {
    return Boolean(node && node.closest && node.closest(EXCLUDED_SELECTOR));
  }

  function isHighLinkDensity(el) {
    const totalLen = cleanSpace(el.innerText || el.textContent).length;
    if (!totalLen) return true;
    let linkLen = 0;
    el.querySelectorAll("a").forEach((a) => {
      linkLen += cleanSpace(a.innerText || a.textContent).length;
    });
    return linkLen / totalLen > 0.65;
  }

  function inspectAccessRestrictions(doc, rawHtml) {
    let isPaywalled = false;
    let hasCaptcha = false;
    let hasLoginWall = false;

    const ldScripts = doc.querySelectorAll("script[type='application/ld+json']");
    ldScripts.forEach((script) => {
      const txt = script.textContent || "";
      if (/"isAccessibleForFree"\s*:\s*(false|"false")/i.test(txt)) {
        isPaywalled = true;
      }
    });

    if (
      doc.querySelector(
        ".articlepaywall, [data-testid='paywall'], iframe[src*='tinypass.com'], iframe[src*='piano.io']"
      )
    ) {
      isPaywalled = true;
    }

    if (
      doc.querySelector(
        "#cf-challenge-running, .cf-challenge, .g-recaptcha, .h-captcha, iframe[src*='recaptcha'], iframe[src*='hcaptcha']"
      )
    ) {
      hasCaptcha = true;
    }

    if (rawHtml && /cf-challenge-running|g-recaptcha|h-captcha/i.test(rawHtml)) {
      hasCaptcha = true;
    }

    if (doc.querySelector("[data-testid='login-wall'], .login-wall, .paywall-container")) {
      hasLoginWall = true;
    }

    return {
      isPaywalled,
      hasCaptcha,
      hasLoginWall,
      restricted: isPaywalled || hasCaptcha || hasLoginWall,
    };
  }

  function extractParagraphsFrom(container) {
    const paragraphs = [];
    const seen = new Set();
    const nodes = container.querySelectorAll("p, div[itemprop='articleBody'] > div");
    nodes.forEach((node) => {
      if (node.tagName === "DIV" && node.querySelector("p")) return;
      const closestExcluded = node.closest(EXCLUDED_SELECTOR);
      if (closestExcluded && closestExcluded !== container) return;
      if (isHighLinkDensity(node)) return;

      const text = cleanSpace(node.innerText || node.textContent);
      if (text.length < 25) return;
      if (
        /^(read more|subscribe|advertisement|copyright|all rights reserved|follow us|photo credit)/i.test(
          text
        )
      ) {
        return;
      }
      if (!seen.has(text)) {
        seen.add(text);
        paragraphs.push(text);
      }
    });
    return paragraphs;
  }

  function extractCandidateHeadline(container, fallbackHeadline) {
    const h1 = container.querySelector("h1");
    if (h1 && !h1.closest(NON_HEADLINE_CONTAINER_SELECTOR)) {
      const h1Text = cleanSpace(h1.innerText || h1.textContent);
      if (h1Text.length >= 6 && !isIgnoredHeading(h1Text)) return h1Text;
    }
    if (fallbackHeadline && !isIgnoredHeading(fallbackHeadline)) {
      return fallbackHeadline;
    }
    const headings = container.querySelectorAll("h2, h3");
    for (const heading of headings) {
      if (heading.closest(NON_HEADLINE_CONTAINER_SELECTOR)) continue;
      const hText = cleanSpace(heading.innerText || heading.textContent);
      if (hText.length >= 6 && !isIgnoredHeading(hText)) return hText;
    }
    return fallbackHeadline;
  }

  function isLikelyArticleUrl(rawHref, baseDocUrl) {
    if (!rawHref) return false;
    const trimmed = rawHref.trim();
    if (!trimmed || trimmed.startsWith("#") || /^javascript:/i.test(trimmed) || /^mailto:/i.test(trimmed)) {
      return false;
    }
    let parsed;
    let base;
    try {
      parsed = new URL(trimmed, baseDocUrl);
      base = new URL(baseDocUrl);
    } catch (_err) {
      return false;
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
    const normTarget = parsed.origin + parsed.pathname.replace(/\/+$/, "");
    const normBase = base.origin + base.pathname.replace(/\/+$/, "");
    if (normTarget === normBase) return false;

    const pathLower = parsed.pathname.toLowerCase();
    if (
      /\/(login|signin|sign-in|signup|register|subscribe|subscription|account|profile|privacy|terms|contact|about|advertise|search|tag|tags|author|authors|topic|topics)\b/.test(
        pathLower
      )
    ) {
      return false;
    }
    return true;
  }

  function urlLooksLikeStory(urlStr) {
    try {
      const u = new URL(urlStr);
      const p = u.pathname;
      return (
        /article\d+\.ece/i.test(p) ||
        /\.(html?|ece)$/i.test(p) ||
        /\/20\d{2}\//.test(p) ||
        /\/[a-z0-9]+-[a-z0-9]+-[a-z0-9]+/i.test(p)
      );
    } catch (_err) {
      return false;
    }
  }

  function detectFullArticleCandidates(doc, docUrl, pageHeadline, accessInfo) {
    const rawContainers = [];
    const seenEls = new Set();

    function addContainers(selector, sourceTag, priority) {
      doc.querySelectorAll(selector).forEach((el) => {
        if (seenEls.has(el) || isExcludedNode(el)) return;
        seenEls.add(el);
        rawContainers.push({ el, sourceTag, priority });
      });
    }

    addContainers("article", "article", 1);
    addContainers(
      ".articlebodycontent, [itemprop='articleBody'], .article-body, .story-body, .post-content, .entry-content, [data-testid='article-body']",
      "articleBody",
      2
    );

    if (rawContainers.length === 0) {
      addContainers("main, [role='main']", "main", 3);
    }

    const uniqueContainers = rawContainers.filter((entry, idx) => {
      return !rawContainers.some(
        (other, j) => j !== idx && entry.el.contains(other.el) && entry.el !== other.el
      );
    });

    const candidates = [];
    const seenBodies = new Set();

    uniqueContainers.forEach(({ el, sourceTag, priority }) => {
      // Prevent <main> fallback from sweeping up an entire category/listing page
      if (sourceTag === "main") {
        const headingLinks = el.querySelectorAll("h2 a[href], h3 a[href], .title a[href]").length;
        if (headingLinks >= 3 || isHighLinkDensity(el)) return;
      }

      const paragraphs = extractParagraphsFrom(el);
      const body = paragraphs.join("\n\n");
      const charCount = cleanSpace(body).length;

      const qualifies =
        (paragraphs.length >= 2 && charCount >= MIN_CANDIDATE_CHARS) ||
        (paragraphs.length === 1 && charCount >= MIN_SINGLE_PARAGRAPH_CHARS);

      if (!qualifies) return;
      if (seenBodies.has(body)) return;
      seenBodies.add(body);

      candidates.push({
        id: `article-${candidates.length}`,
        kind: "full_article",
        headline: extractCandidateHeadline(el, pageHeadline),
        url: docUrl,
        body,
        snippet: paragraphs[0] ? paragraphs[0].slice(0, 220) : "",
        charCount,
        paragraphCount: paragraphs.length,
        sourceTag,
        priority,
        isPaywalled: accessInfo.isPaywalled,
      });
    });

    candidates.sort((a, b) => a.priority - b.priority || b.charCount - a.charCount);
    return candidates.slice(0, 6).map((c, idx) => ({
      ...c,
      id: `article-${idx}`,
    }));
  }

  function detectListingCards(doc, docUrl) {
    const cards = [];
    const seenUrls = new Set();
    const seenHeadlines = new Set();

    const anchorSelectors = [
      "article h1 a[href]",
      "article h2 a[href]",
      "article h3 a[href]",
      "article h4 a[href]",
      ".element h2 a[href]",
      ".element h3 a[href]",
      ".element .title a[href]",
      ".story-card h2 a[href]",
      ".story-card h3 a[href]",
      ".story-card .title a[href]",
      "[class*='story-card'] h2 a[href]",
      "[class*='story-card'] h3 a[href]",
      "[class*='story-card'] .title a[href]",
      "[class*='news-card'] a[href]",
      "[class*='article-card'] a[href]",
      "h2.title a[href]",
      "h3.title a[href]",
      "main h2 a[href]",
      "main h3 a[href]",
      "[role='main'] h2 a[href]",
      "[role='main'] h3 a[href]",
      "section h2 a[href]",
      "section h3 a[href]",
    ].join(",");

    const cardContainerSelector =
      "article, .element, .story-card, [class*='story-card'], [class*='news-card'], [class*='article-card'], .story, .card";

    doc.querySelectorAll(anchorSelectors).forEach((anchor) => {
      if (anchor.closest(NON_HEADLINE_CONTAINER_SELECTOR)) return;

      const rawHref = anchor.getAttribute("href");
      if (!isLikelyArticleUrl(rawHref, docUrl)) return;

      const resolvedUrl = new URL(rawHref, docUrl).href;
      const urlKey = resolvedUrl.split("#")[0];

      const headline = cleanSpace(anchor.innerText || anchor.textContent);
      const wordCount = headline ? headline.split(/\s+/).length : 0;
      if (headline.length < MIN_LISTING_HEADLINE_CHARS || wordCount < MIN_LISTING_HEADLINE_WORDS) {
        return;
      }

      const cardEl = anchor.closest(cardContainerSelector);
      const inNewsCard = Boolean(
        anchor.closest("article, .element, .story-card, [class*='story-card'], [class*='news-card'], [class*='article-card'], .title")
      );
      if (!inNewsCard && !urlLooksLikeStory(resolvedUrl)) {
        return;
      }

      if (seenUrls.has(urlKey) || seenHeadlines.has(headline.toLowerCase())) return;

      // Extract optional snippet ONLY from inside this single card container (never siblings)
      let snippet = "";
      if (cardEl && !cardEl.querySelector("main")) {
        const subEl = cardEl.querySelector(".sub-text, .lead-text, p");
        if (subEl && !subEl.closest(NON_HEADLINE_CONTAINER_SELECTOR)) {
          const sText = cleanSpace(subEl.innerText || subEl.textContent);
          if (
            sText.length >= 25 &&
            sText.toLowerCase() !== headline.toLowerCase() &&
            !sText.includes(headline)
          ) {
            snippet = sText;
          }
        }
      }

      seenUrls.add(urlKey);
      seenHeadlines.add(headline.toLowerCase());

      cards.push({
        id: `listing-${cards.length}`,
        kind: "listing_card",
        headline,
        url: resolvedUrl,
        body: snippet,
        snippet,
        charCount: snippet.length,
        paragraphCount: snippet ? 1 : 0,
        sourceTag: cardEl ? cardEl.tagName.toLowerCase() : "headline-link",
      });
    });

    return cards.slice(0, 15).map((c, idx) => ({
      ...c,
      id: `listing-${idx}`,
    }));
  }

  function inspectSelection(doc, pageHeadline) {
    const sel = window.getSelection ? window.getSelection() : null;
    const rawText = sel ? String(sel.toString() || "").trim() : "";
    const normalized = cleanSpace(rawText);
    if (!normalized) {
      return { text: "", charCount: 0, looksHeadlineOnly: false };
    }

    const h1 = doc.querySelector("article h1, main h1, h1");
    const h1Text = h1 ? cleanSpace(h1.innerText || h1.textContent) : "";
    const normLower = normalized.toLowerCase();
    const matchesHeadline =
      (h1Text && normLower === h1Text.toLowerCase()) ||
      (pageHeadline && normLower === pageHeadline.toLowerCase());
    const singleShortLine =
      !rawText.includes("\n") && normalized.length < 160 && !/[.!?]\s+\S/.test(normalized);

    return {
      text: rawText,
      charCount: normalized.length,
      looksHeadlineOnly: Boolean(matchesHeadline || (singleShortLine && normalized.length < 120)),
    };
  }

  function extractFromDocument(doc, docUrl, rawHtml) {
    const pageHeadline = getBestPageHeadline(doc);
    const accessInfo = inspectAccessRestrictions(doc, rawHtml || "");
    const fullArticles = detectFullArticleCandidates(doc, docUrl, pageHeadline, accessInfo);
    const listingCards = fullArticles.length > 0 ? [] : detectListingCards(doc, docUrl);
    const candidates = fullArticles.length > 0 ? fullArticles : listingCards;

    return {
      url: docUrl,
      pageTitle: cleanSpace(doc.title || ""),
      pageHeadline,
      pageType:
        fullArticles.length > 0
          ? "article"
          : listingCards.length > 0
            ? "listing"
            : "other",
      accessInfo,
      candidates,
    };
  }

  async function fetchSameOriginArticle(targetUrl) {
    let target;
    try {
      target = new URL(targetUrl, window.location.href);
    } catch (_err) {
      return {
        ok: false,
        reason: "invalid_url",
        message: "The selected article link is not a valid URL.",
      };
    }

    if (target.origin !== window.location.origin) {
      return {
        ok: false,
        reason: "cross_origin",
        message:
          "This article links to a different website domain. Click 'Open Article' to view it in a new tab, then run TruthLens AI there.",
      };
    }

    try {
      const response = await fetch(target.href, {
        method: "GET",
        credentials: "omit",
        redirect: "follow",
      });

      if (!response.ok) {
        return {
          ok: false,
          reason: "http_error",
          status: response.status,
          message: `The publisher returned HTTP ${response.status} when loading the article page. Click 'Open Article' to view it directly.`,
        };
      }

      const finalUrl = response.url || target.href;
      if (/\/(login|signin|subscribe|paywall|captcha)/i.test(finalUrl)) {
        return {
          ok: false,
          reason: "access_restricted",
          message:
            "This article redirected to a login or subscription gate. TruthLens will not bypass access restrictions. Click 'Open Article' to view it directly.",
        };
      }

      const html = await response.text();
      const doc = new DOMParser().parseFromString(html, "text/html");
      const accessInfo = inspectAccessRestrictions(doc, html);

      if (accessInfo.restricted) {
        return {
          ok: false,
          reason: "access_restricted",
          message:
            "This article is marked as subscriber/paywalled or CAPTCHA-gated by the site, so full text cannot be loaded automatically. Click 'Open Article' to view it in your browser.",
        };
      }

      const extracted = extractFromDocument(doc, finalUrl, html);
      const fullArticle = extracted.candidates.find((c) => c.kind === "full_article");
      if (!fullArticle || fullArticle.charCount < 50) {
        return {
          ok: false,
          reason: "insufficient_content",
          message:
            "Full article text could not be extracted from the linked page automatically. Click 'Open Article' to open it and analyze or select text there.",
        };
      }

      return {
        ok: true,
        article: fullArticle,
      };
    } catch (_err) {
      return {
        ok: false,
        reason: "fetch_failed",
        message:
          "Unable to load the linked article page automatically. Click 'Open Article' to open it directly.",
      };
    }
  }

  // Expose helper in extension isolated world for on-demand listing fetch
  window.__truthlensFetchSameOriginArticle = fetchSameOriginArticle;

  const pageData = extractFromDocument(document, window.location.href, "");
  const selection = inspectSelection(document, pageData.pageHeadline);

  return {
    ...pageData,
    selection,
  };
})();
