(function () {
  "use strict";

  const MIN_BODY_CHARS = 50;
  const PREVIEW_MAX_CHARS = 1200;
  const HEALTH_TIMEOUT_MS = 75000;
  const ANALYZE_TIMEOUT_MS = 95000;
  const COLD_START_HINT_MS = 4500;

  const cfg = window.TRUTHLENS_EXT_CONFIG || {};
  const API_BASE = typeof cfg.API_BASE_URL === "string"
    ? cfg.API_BASE_URL.replace(/\/+$/, "")
    : "http://127.0.0.1:5000";

  const backendStatusBadge = document.getElementById("backend-status-badge");
  const globalError = document.getElementById("global-error");

  const sourceSection = document.getElementById("source-section");
  const rescanBtn = document.getElementById("rescan-btn");
  const sourceModeTabs = document.getElementById("source-mode-tabs");
  const modeSelectionBtn = document.getElementById("mode-selection-btn");
  const modeArticleBtn = document.getElementById("mode-article-btn");
  const candidatePicker = document.getElementById("candidate-picker");
  const candidatePickerHelp = document.getElementById("candidate-picker-help");
  const candidateList = document.getElementById("candidate-list");

  const noArticleState = document.getElementById("no-article-state");
  const noArticleMessage = document.getElementById("no-article-message");
  const retryScanBtn = document.getElementById("retry-scan-btn");

  const previewSection = document.getElementById("preview-section");
  const previewSourceBadge = document.getElementById("preview-source-badge");
  const previewHeadline = document.getElementById("preview-headline");
  const previewUrlGroup = document.getElementById("preview-url-group");
  const previewUrlBox = document.getElementById("preview-url-box");
  const previewCharCount = document.getElementById("preview-char-count");
  const previewBodyBox = document.getElementById("preview-body-box");
  const listingActionsRow = document.getElementById("listing-actions-row");
  const fetchArticleBtn = document.getElementById("fetch-article-btn");
  const openArticleBtn = document.getElementById("open-article-btn");
  const previewInfo = document.getElementById("preview-info");
  const previewValidation = document.getElementById("preview-validation");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeBtnText = document.getElementById("analyze-btn-text");
  const previewRescanBtn = document.getElementById("preview-rescan-btn");
  const loadingBox = document.getElementById("loading-box");
  const loadingText = document.getElementById("loading-text");

  const resultsSection = document.getElementById("results-section");
  const resultsMeta = document.getElementById("results-meta");
  const resultsWarnings = document.getElementById("results-warnings");
  const resetBtn = document.getElementById("reset-btn");

  const mlBadge = document.getElementById("ml-badge");
  const mlModelMeta = document.getElementById("ml-model-meta");
  const mlProbs = document.getElementById("ml-probs");
  const mlNoProb = document.getElementById("ml-no-prob");
  const mlInterpretation = document.getElementById("ml-interpretation");
  const mlDisclaimer = document.getElementById("ml-disclaimer");

  const groqBadge = document.getElementById("groq-badge");
  const groqBody = document.getElementById("groq-body");

  const evidenceBadge = document.getElementById("evidence-badge");
  const evidenceBody = document.getElementById("evidence-body");

  let activeTabId = null;
  let pageData = null;
  let activeMode = null; // "selection" | "article"
  let selectedCandidateIndex = 0;
  let currentBodyText = "";
  let isBusy = false;
  const fetchedCache = new Map(); // candidate url -> { ok, article?, message?, reason? }

  function apiUrl(path) {
    return `${API_BASE}${path}`;
  }

  function clearElement(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function setBadge(el, text, variant) {
    el.textContent = text;
    el.className = `badge badge-${variant}`;
  }

  function showAlert(el, message) {
    if (!message) {
      el.textContent = "";
      el.classList.add("hidden");
      return;
    }
    el.textContent = message;
    el.classList.remove("hidden");
  }

  function normalizedLen(text) {
    return String(text || "").replace(/\s+/g, " ").trim().length;
  }

  function getExtensionOriginHint() {
    if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id) {
      return `chrome-extension://${chrome.runtime.id}`;
    }
    return "chrome-extension://<YOUR_EXTENSION_ID>";
  }

  function formatNetworkError(actionLabel) {
    return (
      `Could not reach the TruthLens Flask backend at ${API_BASE} while ${actionLabel}. ` +
      `Ensure Flask is running and ALLOWED_ORIGINS includes ${getExtensionOriginHint()}.`
    );
  }

  async function checkBackendHealth() {
    setBadge(backendStatusBadge, "Checking...", "neutral");
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    const wakeHintId = setTimeout(() => {
      setBadge(backendStatusBadge, "Waking...", "warning");
    }, COLD_START_HINT_MS);
    try {
      const resp = await fetch(apiUrl("/health"), {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      const data = await resp.json();
      if (resp.ok && data.status === "ok") {
        setBadge(backendStatusBadge, "Backend Online", "real");
      } else {
        setBadge(backendStatusBadge, "Backend Degraded", "warning");
      }
    } catch (err) {
      setBadge(backendStatusBadge, "Backend Offline", "fake");
      if (err && err.name === "AbortError") {
        showAlert(
          globalError,
          `Backend health check at ${API_BASE} timed out while waking. Click Rescan to retry.`
        );
      } else {
        showAlert(globalError, formatNetworkError("checking /health"));
      }
    } finally {
      clearTimeout(timeoutId);
      clearTimeout(wakeHintId);
    }
  }

  function getActiveCandidate() {
    const candidates = (pageData && pageData.candidates) || [];
    return candidates[selectedCandidateIndex] || candidates[0] || null;
  }

  function getEffectiveCandidateState() {
    const cand = getActiveCandidate();
    if (!cand) return null;
    if (cand.kind === "listing_card" && cand.url && fetchedCache.has(cand.url)) {
      const cached = fetchedCache.get(cand.url);
      if (cached && cached.ok && cached.article) {
        return {
          ...cand,
          kind: "full_article",
          headline: cached.article.headline || cand.headline,
          body: cached.article.body,
          charCount: cached.article.charCount,
          sourceTag: `${cached.article.sourceTag} (fetched)`,
          isPaywalled: Boolean(cached.article.isPaywalled),
          fetchStatus: cached,
        };
      }
      return { ...cand, fetchStatus: cached };
    }
    return { ...cand, fetchStatus: null };
  }

  function validateActiveContent(effectiveCand) {
    if (activeMode === "selection") {
      const normLen = normalizedLen(currentBodyText);
      if (!normLen) {
        return "No selected text is available to analyze.";
      }
      if (pageData && pageData.selection && pageData.selection.looksHeadlineOnly) {
        return (
          "Your selection appears to contain only a headline. " +
          "TruthLens requires full article body text (at least 50 cleaned characters) and will not analyze a headline alone."
        );
      }
      if (normLen < MIN_BODY_CHARS) {
        return (
          `Selected text is too short (${normLen} normalized characters). ` +
          `Minimum required is ${MIN_BODY_CHARS} cleaned characters.`
        );
      }
      return null;
    }

    if (!effectiveCand) {
      return "No article selected.";
    }

    if (effectiveCand.kind === "listing_card") {
      if (effectiveCand.fetchStatus && !effectiveCand.fetchStatus.ok) {
        return effectiveCand.fetchStatus.message;
      }
      return (
        "This is a headline card from a news listing page; full article body text is required. " +
        "Click 'Load Full Article' (if accessible) or 'Open Article' to view and analyze the full article page."
      );
    }

    const normLen = normalizedLen(currentBodyText);
    if (normLen < MIN_BODY_CHARS) {
      return (
        `Extracted body text is too short (${normLen} normalized characters). ` +
        `Minimum required is ${MIN_BODY_CHARS} cleaned characters.`
      );
    }
    return null;
  }

  function shortenUrlDisplay(urlStr) {
    try {
      const u = new URL(urlStr);
      const path = u.pathname.length > 48 ? `${u.pathname.slice(0, 45)}...` : u.pathname;
      return `${u.hostname}${path}`;
    } catch (_err) {
      return urlStr;
    }
  }

  function renderCandidateList() {
    clearElement(candidateList);
    const candidates = (pageData && pageData.candidates) || [];
    const hasListingCards = candidates.some((c) => c.kind === "listing_card");

    if (activeMode !== "article" || (candidates.length <= 1 && !hasListingCards)) {
      candidatePicker.classList.add("hidden");
      return;
    }

    candidatePickerHelp.textContent = hasListingCards
      ? `Found ${candidates.length} news article cards on this page. Select one to load or open:`
      : "Multiple article candidates detected. Choose one to review:";

    candidatePicker.classList.remove("hidden");
    candidates.forEach((cand, idx) => {
      const label = document.createElement("label");
      label.className = `candidate-item${idx === selectedCandidateIndex ? " selected" : ""}`;

      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "article-candidate";
      radio.checked = idx === selectedCandidateIndex;
      radio.addEventListener("change", () => {
        selectedCandidateIndex = idx;
        renderCandidateList();
        updatePreviewFromState();
      });

      const info = document.createElement("div");
      const titleDiv = document.createElement("div");
      titleDiv.className = "candidate-title";
      titleDiv.textContent = cand.headline || `Detected Article ${idx + 1}`;

      const metaDiv = document.createElement("div");
      metaDiv.className = "candidate-meta";
      if (cand.kind === "listing_card") {
        const cached = cand.url ? fetchedCache.get(cand.url) : null;
        const statusSuffix = cached && cached.ok ? " • full text loaded" : " • listing card";
        metaDiv.textContent = `${shortenUrlDisplay(cand.url || "")}${statusSuffix}`;
      } else {
        metaDiv.textContent = `${cand.charCount} chars • <${cand.sourceTag}>`;
      }

      info.appendChild(titleDiv);
      info.appendChild(metaDiv);
      label.appendChild(radio);
      label.appendChild(info);
      candidateList.appendChild(label);
    });
  }

  function updatePreviewFromState() {
    if (!pageData) return;

    const hasSelection = Boolean(pageData.selection && pageData.selection.text);
    const candidates = pageData.candidates || [];
    const hasCandidates = candidates.length > 0;

    resultsSection.classList.add("hidden");
    showAlert(previewInfo, "");

    if (!hasSelection && !hasCandidates) {
      sourceSection.classList.add("hidden");
      previewSection.classList.add("hidden");
      noArticleState.classList.remove("hidden");
      noArticleMessage.textContent =
        "No suitable news article or article listing was detected on this page (menus, sidebars, and ads were excluded).";
      return;
    }

    noArticleState.classList.add("hidden");
    sourceSection.classList.remove("hidden");

    if (hasSelection && hasCandidates) {
      sourceModeTabs.classList.remove("hidden");
    } else {
      sourceModeTabs.classList.add("hidden");
    }

    modeSelectionBtn.classList.toggle("active", activeMode === "selection");
    modeArticleBtn.classList.toggle("active", activeMode === "article");
    renderCandidateList();

    let effectiveCand = null;
    if (activeMode === "selection") {
      setBadge(previewSourceBadge, "Selected Text", "indigo");
      previewHeadline.value = pageData.pageHeadline || "";
      currentBodyText = pageData.selection.text || "";
      previewUrlGroup.classList.add("hidden");
      listingActionsRow.classList.add("hidden");
    } else {
      effectiveCand = getEffectiveCandidateState();
      if (!effectiveCand) return;

      const isListing = effectiveCand.kind === "listing_card";
      setBadge(
        previewSourceBadge,
        isListing ? "Listing Card" : `Detected (${effectiveCand.sourceTag})`,
        isListing ? "warning" : "indigo"
      );
      previewHeadline.value = effectiveCand.headline || pageData.pageHeadline || "";
      currentBodyText = effectiveCand.body || "";

      if (effectiveCand.url && (isListing || (effectiveCand.fetchStatus && effectiveCand.fetchStatus.ok))) {
        previewUrlGroup.classList.remove("hidden");
        previewUrlBox.textContent = effectiveCand.url;
        listingActionsRow.classList.remove("hidden");
        fetchArticleBtn.classList.toggle("hidden", !isListing);
      } else {
        previewUrlGroup.classList.add("hidden");
        listingActionsRow.classList.add("hidden");
      }

      if (effectiveCand.isPaywalled) {
        showAlert(
          previewInfo,
          "This page shows a subscriber paywall marker; only the visible portion of the article was extracted."
        );
      }
    }

    const normLen = normalizedLen(currentBodyText);
    previewCharCount.textContent = `~${normLen} chars`;
    previewCharCount.className = `char-count${normLen >= MIN_BODY_CHARS && (!effectiveCand || effectiveCand.kind !== "listing_card") ? " ready" : ""}`;

    const trimmed = currentBodyText.trim();
    if (!trimmed) {
      previewBodyBox.textContent =
        "(Listing card has no full body snippet on this category page. Click 'Load Full Article' or 'Open Article'.)";
    } else if (trimmed.length > PREVIEW_MAX_CHARS) {
      previewBodyBox.textContent =
        `${trimmed.slice(0, PREVIEW_MAX_CHARS)}...\n\n[Preview truncated — full ${normLen}-character text will be sent on Analyze]`;
    } else {
      previewBodyBox.textContent = trimmed;
    }

    const validationError = validateActiveContent(effectiveCand);
    showAlert(previewValidation, validationError || "");
    analyzeBtn.disabled = Boolean(validationError) || isBusy;

    previewSection.classList.remove("hidden");
  }

  async function scanActiveTab() {
    showAlert(globalError, "");
    showAlert(previewValidation, "");
    showAlert(previewInfo, "");
    resultsSection.classList.add("hidden");
    noArticleState.classList.add("hidden");
    previewSection.classList.add("hidden");
    sourceSection.classList.add("hidden");
    fetchedCache.clear();

    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab || typeof tab.id !== "number") {
        noArticleState.classList.remove("hidden");
        noArticleMessage.textContent = "No active browser tab found.";
        return;
      }
      if (
        tab.url &&
        (/^(chrome|edge|about|chrome-extension):/i.test(tab.url) ||
          tab.url.startsWith("https://chromewebstore.google.com"))
      ) {
        noArticleState.classList.remove("hidden");
        noArticleMessage.textContent =
          "Browser-internal pages and extension stores restrict script access. Open a standard news webpage to analyze an article.";
        return;
      }

      activeTabId = tab.id;
      const injected = await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        files: ["content.js"],
      });

      const extracted = injected && injected[0] ? injected[0].result : null;
      if (!extracted) {
        noArticleState.classList.remove("hidden");
        noArticleMessage.textContent = "Could not inspect this page's content.";
        return;
      }

      pageData = extracted;
      selectedCandidateIndex = 0;

      const hasSelection = Boolean(pageData.selection && pageData.selection.text);
      const hasCandidates = Array.isArray(pageData.candidates) && pageData.candidates.length > 0;

      if (hasSelection) {
        activeMode = "selection";
      } else if (hasCandidates) {
        activeMode = "article";
      } else {
        activeMode = null;
      }

      updatePreviewFromState();
    } catch (_err) {
      noArticleState.classList.remove("hidden");
      noArticleMessage.textContent =
        "Unable to read this webpage (it may be a restricted browser page or PDF). Open an HTML article page or copy/paste text into the TruthLens dashboard.";
    }
  }

  function setBusy(busy, message) {
    isBusy = busy;
    analyzeBtn.disabled = busy;
    fetchArticleBtn.disabled = busy;
    openArticleBtn.disabled = busy;
    previewRescanBtn.disabled = busy;
    rescanBtn.disabled = busy;
    loadingText.textContent = message || "Working...";
    loadingBox.classList.toggle("hidden", !busy);
  }

  async function handleFetchFullArticle() {
    if (isBusy || activeTabId === null) return;
    const cand = getActiveCandidate();
    if (!cand || !cand.url) return;

    showAlert(globalError, "");
    setBusy(true, "Loading full article text from linked page...");
    try {
      const results = await chrome.scripting.executeScript({
        target: { tabId: activeTabId },
        func: (targetUrl) => {
          if (typeof window.__truthlensFetchSameOriginArticle !== "function") {
            return {
              ok: false,
              reason: "missing_helper",
              message: "Please click Rescan and try loading the article again.",
            };
          }
          return window.__truthlensFetchSameOriginArticle(targetUrl);
        },
        args: [cand.url],
      });

      const outcome = results && results[0] ? results[0].result : null;
      if (!outcome) {
        fetchedCache.set(cand.url, {
          ok: false,
          reason: "empty_result",
          message: "Could not load the linked article. Click 'Open Article' to view it directly.",
        });
      } else {
        fetchedCache.set(cand.url, outcome);
      }
    } catch (_err) {
      fetchedCache.set(cand.url, {
        ok: false,
        reason: "script_error",
        message: "Unable to fetch the linked article automatically. Click 'Open Article' to view it directly.",
      });
    } finally {
      setBusy(false);
      renderCandidateList();
      updatePreviewFromState();
    }
  }

  function handleOpenArticle() {
    const cand = getActiveCandidate();
    if (!cand || !cand.url) return;
    if (typeof chrome !== "undefined" && chrome.tabs && typeof chrome.tabs.create === "function") {
      chrome.tabs.create({ url: cand.url });
    }
  }

  function renderMlCard(ml) {
    clearElement(mlProbs);
    if (!ml || typeof ml !== "object") {
      setBadge(mlBadge, "Unavailable", "warning");
      mlModelMeta.textContent = "No ML result returned.";
      mlProbs.classList.add("hidden");
      mlNoProb.classList.add("hidden");
      mlInterpretation.textContent = "";
      mlDisclaimer.textContent = "";
      return;
    }

    const label = String(ml.predicted_label || "Unknown");
    const variant = label.toLowerCase() === "real" ? "real" : label.toLowerCase() === "fake" ? "fake" : "neutral";
    setBadge(mlBadge, `Pattern: ${label}`, variant);
    mlModelMeta.textContent = ml.model_type ? `Model: ${ml.model_type}` : "";

    if (ml.supports_probabilities && ml.class_probabilities && typeof ml.class_probabilities === "object") {
      mlProbs.classList.remove("hidden");
      mlNoProb.classList.add("hidden");
      Object.entries(ml.class_probabilities).forEach(([cls, prob]) => {
        const pct = Math.max(0, Math.min(100, Number(prob) * 100));
        const row = document.createElement("div");
        row.className = "prob-row";

        const labelRow = document.createElement("div");
        labelRow.className = "prob-label";
        const left = document.createElement("span");
        left.textContent = `${cls} writing-pattern score`;
        const right = document.createElement("span");
        right.textContent = `${pct.toFixed(2)}%`;
        labelRow.appendChild(left);
        labelRow.appendChild(right);

        const track = document.createElement("div");
        track.className = "prob-track";
        const fill = document.createElement("div");
        const fillCls =
          cls.toLowerCase() === "real"
            ? "prob-fill-real"
            : cls.toLowerCase() === "fake"
              ? "prob-fill-fake"
              : "prob-fill-default";
        fill.className = `prob-fill ${fillCls}`;
        fill.style.width = `${pct.toFixed(2)}%`;

        track.appendChild(fill);
        row.appendChild(labelRow);
        row.appendChild(track);
        mlProbs.appendChild(row);
      });
    } else {
      mlProbs.classList.add("hidden");
      mlNoProb.classList.remove("hidden");
      mlNoProb.textContent = "Probabilities are not supported by this classifier; only the predicted class is shown.";
    }

    mlInterpretation.textContent =
      ml.interpretation ||
      "ISOT writing-pattern classification only. This score does not verify factual truth.";
    mlDisclaimer.textContent = ml.disclaimer || "";
  }

  function renderGroqCard(ai) {
    clearElement(groqBody);
    if (!ai || ai.status !== "completed") {
      setBadge(groqBadge, "Unavailable", "warning");
      const box = document.createElement("div");
      box.className = "alert alert-warning";
      box.style.marginTop = "0";
      const strong = document.createElement("strong");
      strong.textContent = "AI claim analysis could not be completed.";
      const p = document.createElement("p");
      p.style.margin = "3px 0 0";
      p.textContent =
        (ai && ai.message) ||
        "Groq AI is unavailable. The ML writing-pattern prediction above remains valid.";
      box.appendChild(strong);
      box.appendChild(p);
      groqBody.appendChild(box);
      return;
    }

    setBadge(groqBadge, "Completed", "indigo");
    if (ai.summary) {
      const h = document.createElement("p");
      h.className = "sub-heading";
      h.textContent = "Summary";
      const p = document.createElement("p");
      p.style.margin = "0";
      p.textContent = ai.summary;
      groqBody.appendChild(h);
      groqBody.appendChild(p);
    }

    const claims = Array.isArray(ai.claims) ? ai.claims : [];
    const ch = document.createElement("p");
    ch.className = "sub-heading";
    ch.textContent = `Claims Identified (${claims.length})`;
    groqBody.appendChild(ch);

    if (claims.length === 0) {
      const none = document.createElement("p");
      none.className = "muted-small";
      none.textContent = "No specific checkable claims were extracted.";
      groqBody.appendChild(none);
    } else {
      const list = document.createElement("ul");
      list.className = "claim-list";
      claims.forEach((item) => {
        const li = document.createElement("li");
        li.className = "claim-item";
        const top = document.createElement("div");
        top.className = "claim-top";
        const txt = document.createElement("span");
        txt.className = "claim-text";
        txt.textContent = item.claim || "";
        const cat = document.createElement("span");
        cat.className = "badge badge-indigo";
        cat.textContent = String(item.category || "claim").replace(/_/g, " ");
        top.appendChild(txt);
        top.appendChild(cat);
        li.appendChild(top);
        if (item.explanation) {
          const exp = document.createElement("p");
          exp.className = "claim-exp";
          exp.textContent = item.explanation;
          li.appendChild(exp);
        }
        list.appendChild(li);
      });
      groqBody.appendChild(list);
    }

    const suspicious = Array.isArray(ai.unsupported_or_suspicious_statements)
      ? ai.unsupported_or_suspicious_statements
      : [];
    if (suspicious.length > 0) {
      const sh = document.createElement("p");
      sh.className = "sub-heading";
      sh.textContent = `Unsupported / Suspicious Statements (${suspicious.length})`;
      groqBody.appendChild(sh);
      const sList = document.createElement("ul");
      sList.className = "claim-list";
      suspicious.forEach((item) => {
        const li = document.createElement("li");
        li.className = "claim-item";
        const st = document.createElement("div");
        st.className = "claim-text";
        st.textContent = item.statement || "";
        li.appendChild(st);
        if (item.reason) {
          const rs = document.createElement("p");
          rs.className = "claim-exp";
          rs.textContent = item.reason;
          li.appendChild(rs);
        }
        sList.appendChild(li);
      });
      groqBody.appendChild(sList);
    }

    if (ai.opinions_vs_facts_note) {
      const ovf = document.createElement("div");
      ovf.className = "info-note";
      const lbl = document.createElement("strong");
      lbl.textContent = "Facts vs. Opinions: ";
      ovf.appendChild(lbl);
      ovf.appendChild(document.createTextNode(ai.opinions_vs_facts_note));
      groqBody.appendChild(ovf);
    }

    if (ai.verification_limitations) {
      const lim = document.createElement("p");
      lim.className = "muted-small";
      lim.textContent = ai.verification_limitations;
      groqBody.appendChild(lim);
    }
  }

  function isSafeExternalUrl(url) {
    return typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"));
  }

  function renderEvidenceCard(ev) {
    clearElement(evidenceBody);
    if (!ev || ev.status === "not_configured") {
      setBadge(evidenceBadge, "Not Configured", "warning");
      const box = document.createElement("div");
      box.className = "info-note";
      const strong = document.createElement("strong");
      strong.textContent = "Evidence retrieval is not configured yet.";
      const p = document.createElement("p");
      p.style.margin = "3px 0 0";
      p.textContent =
        (ev && ev.note) ||
        "No external fact-checking database or web search retrieval is connected.";
      box.appendChild(strong);
      box.appendChild(p);
      evidenceBody.appendChild(box);
      return;
    }

    if (ev.status === "unavailable") {
      setBadge(evidenceBadge, "Unavailable", "warning");
      const box = document.createElement("div");
      box.className = "alert alert-warning";
      box.style.marginTop = "0";
      const strong = document.createElement("strong");
      strong.textContent = "External evidence retrieval failed.";
      const p = document.createElement("p");
      p.style.margin = "3px 0 0";
      p.textContent = ev.message || "Upstream provider failed or timed out.";
      box.appendChild(strong);
      box.appendChild(p);
      evidenceBody.appendChild(box);
      return;
    }

    if (ev.status === "no_results") {
      setBadge(evidenceBadge, "No Matches", "neutral");
    } else {
      setBadge(evidenceBadge, "Completed", "real");
    }

    const metaParts = [];
    if (ev.query_used) metaParts.push(`Query: "${ev.query_used}"`);
    if (Array.isArray(ev.providers_used) && ev.providers_used.length > 0) {
      metaParts.push(`Providers: ${ev.providers_used.join(", ")}`);
    }
    if (metaParts.length > 0) {
      const meta = document.createElement("p");
      meta.className = "muted-small";
      meta.textContent = metaParts.join(" • ");
      evidenceBody.appendChild(meta);
    }

    if (ev.status === "no_results") {
      const box = document.createElement("div");
      box.className = "info-note";
      box.textContent = ev.message || "No matching fact-check reviews or related news articles found.";
      evidenceBody.appendChild(box);
      if (ev.note) {
        const lim = document.createElement("p");
        lim.className = "muted-small";
        lim.textContent = ev.note;
        evidenceBody.appendChild(lim);
      }
      return;
    }

    const factChecks = Array.isArray(ev.fact_checks) ? ev.fact_checks : [];
    const fcHeading = document.createElement("p");
    fcHeading.className = "sub-heading";
    fcHeading.textContent = `Fact-Check Reviews (${factChecks.length})`;
    evidenceBody.appendChild(fcHeading);

    if (factChecks.length === 0) {
      const none = document.createElement("p");
      none.className = "muted-small";
      none.textContent = "No matching ClaimReview fact checks found.";
      evidenceBody.appendChild(none);
    } else {
      const fcList = document.createElement("ul");
      fcList.className = "claim-list";
      factChecks.forEach((fc) => {
        const li = document.createElement("li");
        li.className = "claim-item";

        const top = document.createElement("div");
        top.className = "claim-top";
        const txt = document.createElement("span");
        txt.className = "claim-text";
        txt.textContent = fc.claim_text || "Fact check";
        const rating = document.createElement("span");
        rating.className = "badge badge-indigo";
        rating.textContent = fc.rating || "Reviewed";
        top.appendChild(txt);
        top.appendChild(rating);
        li.appendChild(top);

        const parts = [];
        if (fc.publisher) parts.push(fc.publisher);
        if (fc.claimant) parts.push(`Claimant: ${fc.claimant}`);
        if (fc.review_date) parts.push(fc.review_date);
        if (parts.length > 0) {
          const p = document.createElement("p");
          p.className = "claim-exp";
          p.textContent = parts.join(" • ");
          li.appendChild(p);
        }

        if (isSafeExternalUrl(fc.url)) {
          const a = document.createElement("a");
          a.href = fc.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.className = "ext-link";
          a.textContent = "Open fact check";
          li.appendChild(a);
        }

        fcList.appendChild(li);
      });
      evidenceBody.appendChild(fcList);
    }

    const related = Array.isArray(ev.related_sources) ? ev.related_sources : [];
    const relHeading = document.createElement("p");
    relHeading.className = "sub-heading";
    relHeading.textContent = `Related News Sources (${related.length})`;
    evidenceBody.appendChild(relHeading);

    if (related.length === 0) {
      const none = document.createElement("p");
      none.className = "muted-small";
      none.textContent = "No related news articles returned.";
      evidenceBody.appendChild(none);
    } else {
      const relList = document.createElement("ul");
      relList.className = "claim-list";
      related.forEach((src) => {
        const li = document.createElement("li");
        li.className = "claim-item";
        if (isSafeExternalUrl(src.url)) {
          const a = document.createElement("a");
          a.href = src.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.className = "ext-link-title";
          a.textContent = src.title || src.url;
          li.appendChild(a);
        } else {
          const st = document.createElement("div");
          st.className = "claim-text";
          st.textContent = src.title || "";
          li.appendChild(st);
        }

        const srcParts = [];
        if (src.domain) srcParts.push(src.domain);
        if (src.published_date) srcParts.push(src.published_date);
        if (srcParts.length > 0) {
          const meta = document.createElement("p");
          meta.className = "muted-small";
          meta.textContent = srcParts.join(" • ");
          li.appendChild(meta);
        }
        if (src.snippet) {
          const exp = document.createElement("p");
          exp.className = "claim-exp";
          exp.textContent = src.snippet;
          li.appendChild(exp);
        }
        relList.appendChild(li);
      });
      evidenceBody.appendChild(relList);
    }

    if (ev.note) {
      const lim = document.createElement("p");
      lim.className = "muted-small";
      lim.textContent = ev.note;
      evidenceBody.appendChild(lim);
    }
  }

  async function handleAnalyze() {
    if (isBusy) return;
    showAlert(globalError, "");
    const effectiveCand = activeMode === "article" ? getEffectiveCandidateState() : null;
    const validationError = validateActiveContent(effectiveCand);
    if (validationError) {
      showAlert(previewValidation, validationError);
      return;
    }

    analyzeBtnText.textContent = "Analyzing...";
    setBusy(true, "Running ML classification and Groq AI analysis...");
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), ANALYZE_TIMEOUT_MS);
    const wakeHintId = setTimeout(() => {
      loadingText.textContent =
        "Waiting for backend (Render cold start or Groq AI analysis may take up to 60s)...";
    }, COLD_START_HINT_MS);
    try {
      const payload = {
        title: previewHeadline.value.trim(),
        body: currentBodyText.trim(),
      };
      const resp = await fetch(apiUrl("/api/analyze"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      let data = null;
      try {
        data = await resp.json();
      } catch (_parseErr) {
        throw new Error(`Invalid non-JSON response from backend (HTTP ${resp.status}).`);
      }

      if (!resp.ok) {
        const msg = (data && data.message) || `Analysis failed with HTTP ${resp.status}.`;
        showAlert(previewValidation, msg);
        return;
      }

      const inp = data.input || {};
      resultsMeta.textContent = `${inp.title_provided ? "Headline + body" : "Body only"} • ${inp.body_chars_cleaned || 0} cleaned chars`;
      const warnings = Array.isArray(inp.warnings) ? inp.warnings : [];
      showAlert(resultsWarnings, warnings.join(" "));

      renderMlCard(data.ml_prediction);
      renderGroqCard(data.ai_claim_analysis);
      renderEvidenceCard(data.evidence_retrieval);

      previewSection.classList.add("hidden");
      sourceSection.classList.add("hidden");
      resultsSection.classList.remove("hidden");
      setBadge(backendStatusBadge, "Backend Online", "real");
    } catch (err) {
      let msg;
      if (err && err.name === "AbortError") {
        msg = `Request to ${API_BASE} timed out while waiting for the server. If Render was waking from sleep, click Analyze Article again.`;
      } else if (err && err.message && err.message.startsWith("Invalid non-JSON")) {
        msg = err.message;
      } else {
        msg = formatNetworkError("calling /api/analyze");
      }
      showAlert(globalError, msg);
      setBadge(backendStatusBadge, "Backend Offline", "fake");
    } finally {
      clearTimeout(timeoutId);
      clearTimeout(wakeHintId);
      analyzeBtnText.textContent = "Analyze Article";
      setBusy(false);
    }
  }

  modeSelectionBtn.addEventListener("click", () => {
    if (isBusy) return;
    activeMode = "selection";
    updatePreviewFromState();
  });

  modeArticleBtn.addEventListener("click", () => {
    if (isBusy) return;
    activeMode = "article";
    updatePreviewFromState();
  });

  rescanBtn.addEventListener("click", scanActiveTab);
  retryScanBtn.addEventListener("click", scanActiveTab);
  previewRescanBtn.addEventListener("click", scanActiveTab);
  fetchArticleBtn.addEventListener("click", handleFetchFullArticle);
  openArticleBtn.addEventListener("click", handleOpenArticle);
  analyzeBtn.addEventListener("click", handleAnalyze);

  resetBtn.addEventListener("click", () => {
    if (isBusy) return;
    resultsSection.classList.add("hidden");
    updatePreviewFromState();
  });

  checkBackendHealth();
  scanActiveTab();
})();
