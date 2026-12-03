(function () {
  "use strict";

  const MIN_BODY_CHARS = 50;
  const HEALTH_TIMEOUT_MS = 75000;
  const ANALYZE_TIMEOUT_MS = 95000;
  const COLD_START_HINT_MS = 4500;
  const cfg = window.TRUTHLENS_CONFIG || {};
  const API_BASE = typeof cfg.API_BASE_URL === "string" ? cfg.API_BASE_URL.replace(/\/+$/, "") : "";

  const form = document.getElementById("analyze-form");
  const titleInput = document.getElementById("article-title");
  const bodyInput = document.getElementById("article-body");
  const bodyCharCount = document.getElementById("body-char-count");
  const formError = document.getElementById("form-error");
  const formWarning = document.getElementById("form-warning");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeBtnLabel = document.getElementById("analyze-btn-label");
  const clearBtn = document.getElementById("clear-btn");
  const loadingIndicator = document.getElementById("loading-indicator");

  const resultsSection = document.getElementById("results-section");
  const resultsMeta = document.getElementById("results-meta");
  const responseWarnings = document.getElementById("response-warnings");

  const mlBadge = document.getElementById("ml-prediction-badge");
  const mlModelMeta = document.getElementById("ml-model-meta");
  const mlProbsBlock = document.getElementById("ml-probabilities-block");
  const mlNoProbNote = document.getElementById("ml-no-prob-note");
  const mlInterpretation = document.getElementById("ml-interpretation");
  const mlDisclaimer = document.getElementById("ml-disclaimer");

  const groqBadge = document.getElementById("groq-status-badge");
  const groqBody = document.getElementById("groq-result-body");

  const evidenceBadge = document.getElementById("evidence-status-badge");
  const evidenceBody = document.getElementById("evidence-result-body");

  const healthApiBadge = document.getElementById("health-api-badge");
  const healthApiDetail = document.getElementById("health-api-detail");
  const healthMlBadge = document.getElementById("health-ml-badge");
  const healthMlDetail = document.getElementById("health-ml-detail");
  const healthGroqBadge = document.getElementById("health-groq-badge");
  const healthGroqDetail = document.getElementById("health-groq-detail");
  const healthEvidenceBadge = document.getElementById("health-evidence-badge");
  const healthEvidenceDetail = document.getElementById("health-evidence-detail");
  const refreshHealthBtn = document.getElementById("refresh-health-btn");

  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("primary-nav");

  let isSubmitting = false;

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

  function normalizedLength(text) {
    return text.replace(/\s+/g, " ").trim().length;
  }

  function updateCharCounter() {
    const rawLen = bodyInput.value.length;
    const normLen = normalizedLength(bodyInput.value);
    bodyCharCount.textContent = `${rawLen} characters (${normLen} normalized; minimum ${MIN_BODY_CHARS} cleaned)`;
    if (normLen >= MIN_BODY_CHARS) {
      bodyCharCount.classList.add("ready");
    } else {
      bodyCharCount.classList.remove("ready");
    }
  }

  function setSubmittingState(busy) {
    isSubmitting = busy;
    analyzeBtn.disabled = busy;
    clearBtn.disabled = busy;
    analyzeBtnLabel.textContent = busy ? "Analyzing..." : "Analyze Article";
    if (busy) {
      loadingIndicator.classList.remove("hidden");
    } else {
      loadingIndicator.classList.add("hidden");
    }
  }

  async function fetchHealth() {
    setBadge(healthApiBadge, "Checking...", "neutral");
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    const wakeHintId = setTimeout(() => {
      setBadge(healthApiBadge, "Waking...", "warning");
      healthApiDetail.textContent =
        "Waking backend server (Render Free-tier cold starts can take 45–60 seconds)...";
    }, COLD_START_HINT_MS);
    try {
      const response = await fetch(apiUrl("/health"), {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      const data = await response.json();

      if (response.ok && data.status === "ok") {
        setBadge(healthApiBadge, "Online", "real");
        healthApiDetail.textContent = "Flask backend reachable and ready.";
      } else {
        setBadge(healthApiBadge, "Degraded", "warning");
        healthApiDetail.textContent = "Backend responded with degraded startup status.";
      }

      const ml = data.ml_model || {};
      if (ml.loaded && ml.vectorizer_loaded) {
        setBadge(healthMlBadge, "Loaded", "real");
        const modelName = ml.model_name || "ML Classifier";
        const probText = ml.supports_probabilities ? "probabilities enabled" : "label-only";
        healthMlDetail.textContent = `${modelName} ready (${probText}).`;
      } else {
        setBadge(healthMlBadge, "Unavailable", "fake");
        healthMlDetail.textContent = ml.error || "ML artefacts failed to load.";
      }

      const ai = data.ai_service || {};
      if (ai.configured) {
        setBadge(healthGroqBadge, "Configured", "indigo");
        healthGroqDetail.textContent = "Server-side GROQ_API_KEY detected.";
      } else {
        setBadge(healthGroqBadge, "Not Configured", "warning");
        healthGroqDetail.textContent = "GROQ_API_KEY is missing; ML predictions still run.";
      }

      const ev = data.evidence_retrieval || {};
      if (ev.configured || ev.status === "configured") {
        setBadge(healthEvidenceBadge, "Configured", "real");
        const providersText = Array.isArray(ev.providers) && ev.providers.length
          ? `Active providers: ${ev.providers.join(", ")}.`
          : "External evidence retrieval configured.";
        healthEvidenceDetail.textContent = providersText;
      } else if (ev.status === "not_configured") {
        setBadge(healthEvidenceBadge, "Not Configured", "warning");
        healthEvidenceDetail.textContent = "Evidence retrieval is not configured yet.";
      } else {
        setBadge(healthEvidenceBadge, String(ev.status || "Unknown"), "neutral");
        healthEvidenceDetail.textContent = "Evidence retrieval status reported by backend.";
      }
    } catch (err) {
      setBadge(healthApiBadge, "Offline", "fake");
      healthApiDetail.textContent =
        err && err.name === "AbortError"
          ? "Backend health check timed out while waking the server. Click Refresh Status to retry."
          : "Could not connect to Flask backend. Check that the server is running.";
      setBadge(healthMlBadge, "Unknown", "neutral");
      healthMlDetail.textContent = "Waiting for backend connection.";
      setBadge(healthGroqBadge, "Unknown", "neutral");
      healthGroqDetail.textContent = "Waiting for backend connection.";
    } finally {
      clearTimeout(timeoutId);
      clearTimeout(wakeHintId);
    }
  }

  function renderMlPrediction(ml) {
    if (!ml || typeof ml !== "object") {
      setBadge(mlBadge, "Unavailable", "warning");
      mlModelMeta.textContent = "No ML prediction returned.";
      mlProbsBlock.classList.add("hidden");
      mlNoProbNote.classList.add("hidden");
      mlInterpretation.textContent = "";
      mlDisclaimer.textContent = "";
      return;
    }

    const label = String(ml.predicted_label || "Unknown");
    const badgeVariant = label.toLowerCase() === "real" ? "real" : label.toLowerCase() === "fake" ? "fake" : "neutral";
    setBadge(mlBadge, `Pattern: ${label}`, badgeVariant);

    mlModelMeta.textContent = ml.model_type ? `Model: ${ml.model_type}` : "";
    clearElement(mlProbsBlock);

    if (ml.supports_probabilities && ml.class_probabilities && typeof ml.class_probabilities === "object") {
      mlProbsBlock.classList.remove("hidden");
      mlNoProbNote.classList.add("hidden");

      Object.entries(ml.class_probabilities).forEach(([clsName, prob]) => {
        const pct = Math.max(0, Math.min(100, Number(prob) * 100));
        const row = document.createElement("div");
        row.className = "prob-row";

        const labelRow = document.createElement("div");
        labelRow.className = "prob-label-row";

        const left = document.createElement("span");
        left.textContent = `${clsName} writing-pattern score`;
        const right = document.createElement("span");
        right.textContent = `${pct.toFixed(2)}%`;

        labelRow.appendChild(left);
        labelRow.appendChild(right);

        const track = document.createElement("div");
        track.className = "prob-track";

        const fill = document.createElement("div");
        const fillVariant =
          clsName.toLowerCase() === "real"
            ? "prob-fill-real"
            : clsName.toLowerCase() === "fake"
              ? "prob-fill-fake"
              : "prob-fill-default";
        fill.className = `prob-fill ${fillVariant}`;
        fill.style.width = `${pct.toFixed(2)}%`;

        track.appendChild(fill);
        row.appendChild(labelRow);
        row.appendChild(track);
        mlProbsBlock.appendChild(row);
      });
    } else {
      mlProbsBlock.classList.add("hidden");
      mlNoProbNote.classList.remove("hidden");
      mlNoProbNote.textContent = "This classifier does not provide probability scores; only the predicted pattern class is shown.";
    }

    mlInterpretation.textContent =
      ml.interpretation ||
      "ISOT writing-pattern classification only. This does not independently verify factual truth.";
    mlDisclaimer.textContent = ml.disclaimer || "";
  }

  function formatCategoryLabel(cat) {
    if (cat === "factual_claim") return "Factual Claim";
    if (cat === "opinion_or_analysis") return "Opinion / Analysis";
    if (cat === "mixed") return "Mixed";
    return String(cat || "Claim");
  }

  function renderGroqAnalysis(ai) {
    clearElement(groqBody);

    if (!ai || ai.status !== "completed") {
      setBadge(groqBadge, "Unavailable", "warning");

      const alert = document.createElement("div");
      alert.className = "alert alert-warning";
      alert.style.marginTop = "0";
      const title = document.createElement("strong");
      title.textContent = "AI claim analysis could not be completed.";
      const msg = document.createElement("p");
      msg.style.margin = "0.35rem 0 0";
      msg.textContent =
        (ai && ai.message) ||
        "Groq AI is currently unavailable. The ML writing-pattern prediction above remains valid.";
      alert.appendChild(title);
      alert.appendChild(msg);
      groqBody.appendChild(alert);

      if (ai && ai.verification_limitations) {
        const note = document.createElement("p");
        note.className = "muted-note";
        note.textContent = ai.verification_limitations;
        groqBody.appendChild(note);
      }
      return;
    }

    setBadge(groqBadge, "Completed", "indigo");

    if (ai.model) {
      const meta = document.createElement("div");
      meta.className = "meta-line";
      meta.textContent = ai.truncated
        ? `Model: ${ai.model} (body truncated to 12,000 characters)`
        : `Model: ${ai.model}`;
      groqBody.appendChild(meta);
    }

    if (ai.summary) {
      const summaryBox = document.createElement("div");
      const h = document.createElement("p");
      h.className = "subblock-title";
      h.textContent = "Summary";
      const p = document.createElement("p");
      p.style.margin = "0";
      p.textContent = ai.summary;
      summaryBox.appendChild(h);
      summaryBox.appendChild(p);
      groqBody.appendChild(summaryBox);
    }

    const claims = Array.isArray(ai.claims) ? ai.claims : [];
    const claimsSection = document.createElement("div");
    const claimsTitle = document.createElement("p");
    claimsTitle.className = "subblock-title";
    claimsTitle.textContent = `Claims Identified (${claims.length})`;
    claimsSection.appendChild(claimsTitle);

    if (claims.length === 0) {
      const emptyClaims = document.createElement("p");
      emptyClaims.className = "muted-note";
      emptyClaims.textContent = "No specific checkable claims were extracted.";
      claimsSection.appendChild(emptyClaims);
    } else {
      const list = document.createElement("ul");
      list.className = "claim-list";
      claims.forEach((item) => {
        const li = document.createElement("li");
        li.className = "claim-item";

        const top = document.createElement("div");
        top.className = "claim-item-top";

        const claimText = document.createElement("span");
        claimText.className = "claim-text";
        claimText.textContent = item.claim || "";

        const catBadge = document.createElement("span");
        catBadge.className = "badge badge-indigo";
        catBadge.textContent = formatCategoryLabel(item.category);

        top.appendChild(claimText);
        top.appendChild(catBadge);
        li.appendChild(top);

        if (item.explanation) {
          const exp = document.createElement("p");
          exp.className = "claim-explanation";
          exp.textContent = item.explanation;
          li.appendChild(exp);
        }

        if (item.verification_note) {
          const vNote = document.createElement("p");
          vNote.className = "claim-note";
          vNote.textContent = `Uncertainty: ${item.verification_note}`;
          li.appendChild(vNote);
        }

        list.appendChild(li);
      });
      claimsSection.appendChild(list);
    }
    groqBody.appendChild(claimsSection);

    const suspicious = Array.isArray(ai.unsupported_or_suspicious_statements)
      ? ai.unsupported_or_suspicious_statements
      : [];
    const suspSection = document.createElement("div");
    const suspTitle = document.createElement("p");
    suspTitle.className = "subblock-title";
    suspTitle.textContent = `Potentially Misleading or Unsupported Statements (${suspicious.length})`;
    suspSection.appendChild(suspTitle);

    if (suspicious.length === 0) {
      const none = document.createElement("p");
      none.className = "muted-note";
      none.textContent = "No unsupported or sensational statements flagged by the model.";
      suspSection.appendChild(none);
    } else {
      const sList = document.createElement("ul");
      sList.className = "claim-list";
      suspicious.forEach((item) => {
        const li = document.createElement("li");
        li.className = "claim-item";
        const stmt = document.createElement("div");
        stmt.className = "claim-text";
        stmt.textContent = item.statement || "";
        li.appendChild(stmt);
        if (item.reason) {
          const r = document.createElement("p");
          r.className = "claim-explanation";
          r.textContent = item.reason;
          li.appendChild(r);
        }
        sList.appendChild(li);
      });
      suspSection.appendChild(sList);
    }
    groqBody.appendChild(suspSection);

    if (ai.opinions_vs_facts_note) {
      const ovf = document.createElement("div");
      ovf.className = "info-note";
      const label = document.createElement("strong");
      label.textContent = "Facts vs. Opinions: ";
      ovf.appendChild(label);
      ovf.appendChild(document.createTextNode(ai.opinions_vs_facts_note));
      groqBody.appendChild(ovf);
    }

    const lim = document.createElement("p");
    lim.className = "muted-note";
    lim.textContent =
      ai.verification_limitations ||
      "Language-model analysis cannot independently verify facts without external evidence.";
    groqBody.appendChild(lim);
  }

  function isSafeExternalUrl(url) {
    return typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"));
  }

  function renderEvidence(ev) {
    clearElement(evidenceBody);

    if (!ev || ev.status === "not_configured") {
      setBadge(evidenceBadge, "Not Configured", "warning");
      const box = document.createElement("div");
      box.className = "info-note";
      const headline = document.createElement("strong");
      headline.textContent = "Evidence retrieval is not configured yet.";
      const detail = document.createElement("p");
      detail.style.margin = "0.35rem 0 0";
      detail.textContent =
        (ev && ev.note) ||
        "No external fact-checking database or web search retrieval is connected. Neither the ML classifier nor Groq AI serves as independent verification.";
      box.appendChild(headline);
      box.appendChild(detail);
      evidenceBody.appendChild(box);
      return;
    }

    if (ev.status === "unavailable") {
      setBadge(evidenceBadge, "Unavailable", "warning");
      const box = document.createElement("div");
      box.className = "alert alert-warning";
      box.style.marginTop = "0";
      const strong = document.createElement("strong");
      strong.textContent = "External evidence retrieval is temporarily unavailable.";
      const detail = document.createElement("p");
      detail.style.margin = "0.35rem 0 0";
      detail.textContent = ev.message || "Upstream retrieval failed or timed out.";
      box.appendChild(strong);
      box.appendChild(detail);
      evidenceBody.appendChild(box);
      if (ev.note) {
        const note = document.createElement("p");
        note.className = "muted-note";
        note.textContent = ev.note;
        evidenceBody.appendChild(note);
      }
      return;
    }

    if (ev.status === "no_results") {
      setBadge(evidenceBadge, "No Matches", "neutral");
    } else {
      setBadge(evidenceBadge, "Completed", "real");
    }

    const metaParts = [];
    if (ev.query_used) {
      metaParts.push(`Query: "${ev.query_used}"`);
    }
    if (Array.isArray(ev.providers_used) && ev.providers_used.length > 0) {
      metaParts.push(`Providers: ${ev.providers_used.join(", ")}`);
    }
    if (metaParts.length > 0) {
      const meta = document.createElement("div");
      meta.className = "meta-line";
      meta.textContent = metaParts.join(" • ");
      evidenceBody.appendChild(meta);
    }

    if (ev.status === "no_results") {
      const box = document.createElement("div");
      box.className = "info-note";
      box.textContent = ev.message || "No matching fact-check reviews or related news sources were found.";
      evidenceBody.appendChild(box);
      if (ev.note) {
        const note = document.createElement("p");
        note.className = "muted-note";
        note.textContent = ev.note;
        evidenceBody.appendChild(note);
      }
      return;
    }

    const factChecks = Array.isArray(ev.fact_checks) ? ev.fact_checks : [];
    const fcSection = document.createElement("div");
    const fcTitle = document.createElement("p");
    fcTitle.className = "subblock-title";
    fcTitle.textContent = `Fact-Check Reviews (${factChecks.length})`;
    fcSection.appendChild(fcTitle);

    if (factChecks.length === 0) {
      const none = document.createElement("p");
      none.className = "muted-note";
      none.textContent = "No matching ClaimReview fact checks found.";
      fcSection.appendChild(none);
    } else {
      const fcList = document.createElement("ul");
      fcList.className = "claim-list";
      factChecks.forEach((fc) => {
        const li = document.createElement("li");
        li.className = "claim-item";

        const top = document.createElement("div");
        top.className = "claim-item-top";

        const claimTxt = document.createElement("span");
        claimTxt.className = "claim-text";
        claimTxt.textContent = fc.claim_text || "Fact-check review";

        const ratingBadge = document.createElement("span");
        ratingBadge.className = "badge badge-indigo";
        ratingBadge.textContent = fc.rating || "Reviewed";

        top.appendChild(claimTxt);
        top.appendChild(ratingBadge);
        li.appendChild(top);

        const pubParts = [];
        if (fc.publisher) pubParts.push(`Publisher: ${fc.publisher}`);
        if (fc.claimant) pubParts.push(`Claimant: ${fc.claimant}`);
        if (fc.review_date) pubParts.push(`Date: ${fc.review_date}`);
        if (pubParts.length > 0) {
          const meta = document.createElement("p");
          meta.className = "claim-explanation";
          meta.textContent = pubParts.join(" • ");
          li.appendChild(meta);
        }

        if (isSafeExternalUrl(fc.url)) {
          const link = document.createElement("a");
          link.href = fc.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.className = "evidence-link";
          link.textContent = "Read fact check";
          li.appendChild(link);
        }

        fcList.appendChild(li);
      });
      fcSection.appendChild(fcList);
    }
    evidenceBody.appendChild(fcSection);

    const related = Array.isArray(ev.related_sources) ? ev.related_sources : [];
    const relSection = document.createElement("div");
    const relTitle = document.createElement("p");
    relTitle.className = "subblock-title";
    relTitle.textContent = `Related News Sources (${related.length})`;
    relSection.appendChild(relTitle);

    if (related.length === 0) {
      const none = document.createElement("p");
      none.className = "muted-note";
      none.textContent = "No related news articles returned.";
      relSection.appendChild(none);
    } else {
      const relList = document.createElement("ul");
      relList.className = "claim-list";
      related.forEach((src) => {
        const li = document.createElement("li");
        li.className = "claim-item";

        if (isSafeExternalUrl(src.url)) {
          const link = document.createElement("a");
          link.href = src.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.className = "evidence-link-title";
          link.textContent = src.title || src.url;
          li.appendChild(link);
        } else {
          const titleSpan = document.createElement("div");
          titleSpan.className = "claim-text";
          titleSpan.textContent = src.title || "";
          li.appendChild(titleSpan);
        }

        const srcMetaParts = [];
        if (src.domain) srcMetaParts.push(src.domain);
        if (src.published_date) srcMetaParts.push(src.published_date);
        if (srcMetaParts.length > 0) {
          const meta = document.createElement("p");
          meta.className = "claim-note";
          meta.textContent = srcMetaParts.join(" • ");
          li.appendChild(meta);
        }

        if (src.snippet) {
          const snip = document.createElement("p");
          snip.className = "claim-explanation";
          snip.textContent = src.snippet;
          li.appendChild(snip);
        }

        relList.appendChild(li);
      });
      relSection.appendChild(relList);
    }
    evidenceBody.appendChild(relSection);

    if (ev.note) {
      const note = document.createElement("p");
      note.className = "muted-note";
      note.textContent = ev.note;
      evidenceBody.appendChild(note);
    }
  }

  function renderAnalysisResponse(data) {
    const inp = data.input || {};
    const metaParts = [];
    metaParts.push(inp.title_provided ? "Headline + body analyzed" : "Body-only analysis (no headline provided)");
    if (typeof inp.body_chars_raw === "number" && typeof inp.body_chars_cleaned === "number") {
      metaParts.push(`${inp.body_chars_raw} raw chars / ${inp.body_chars_cleaned} cleaned chars`);
    }
    resultsMeta.textContent = metaParts.join(" • ");

    const warnings = Array.isArray(inp.warnings) ? inp.warnings : [];
    showAlert(responseWarnings, warnings.join(" "));

    renderMlPrediction(data.ml_prediction);
    renderGroqAnalysis(data.ai_claim_analysis);
    renderEvidence(data.evidence_retrieval);

    resultsSection.classList.remove("hidden");
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (isSubmitting) {
      return;
    }

    showAlert(formError, "");
    showAlert(formWarning, "");

    const title = titleInput.value.trim();
    const body = bodyInput.value.trim();

    if (!title && !body) {
      showAlert(formError, "Please enter an article body (and optional headline) before analyzing.");
      return;
    }

    if (!body) {
      showAlert(
        formError,
        "Article body is missing (headline-only input). TruthLens requires at least 50 cleaned characters of body text and will not analyze a headline alone."
      );
      return;
    }

    const normBodyLen = normalizedLength(body);
    if (normBodyLen < MIN_BODY_CHARS) {
      showAlert(
        formError,
        `Article body is too short (${normBodyLen} normalized characters). Enter at least ${MIN_BODY_CHARS} cleaned characters for analysis.`
      );
      return;
    }

    if (!title) {
      showAlert(formWarning, "No headline entered. Analysis will run on the article body only.");
    }

    setSubmittingState(true);
    const loadingTextEl = loadingIndicator.querySelector("span:last-child");
    if (loadingTextEl) {
      loadingTextEl.textContent = "Running ML classification and Groq AI claim analysis...";
    }
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), ANALYZE_TIMEOUT_MS);
    const wakeHintId = setTimeout(() => {
      if (loadingTextEl) {
        loadingTextEl.textContent =
          "Still waiting for backend (waking from Render cold start or running Groq AI analysis; may take up to 60s)...";
      }
    }, COLD_START_HINT_MS);
    try {
      const response = await fetch(apiUrl("/api/analyze"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({ title, body }),
        signal: controller.signal,
      });

      let data = null;
      try {
        data = await response.json();
      } catch (_parseErr) {
        throw new Error(`Server returned a non-JSON response (HTTP ${response.status}).`);
      }

      if (!response.ok) {
        const msg = (data && data.message) || `Analysis failed with HTTP ${response.status}.`;
        showAlert(formError, msg);
        return;
      }

      renderAnalysisResponse(data);
    } catch (err) {
      let message;
      if (err && err.name === "AbortError") {
        message = "Analysis request timed out while waiting for the backend. If the server was waking from a cold start, please try again.";
      } else if (err && err.message && err.message.startsWith("Server returned")) {
        message = err.message;
      } else {
        message = "Unable to reach the Flask backend at /api/analyze. Confirm the server is running and try again.";
      }
      showAlert(formError, message);
    } finally {
      clearTimeout(timeoutId);
      clearTimeout(wakeHintId);
      setSubmittingState(false);
    }
  }

  function handleClear() {
    if (isSubmitting) {
      return;
    }
    titleInput.value = "";
    bodyInput.value = "";
    updateCharCounter();
    showAlert(formError, "");
    showAlert(formWarning, "");
    showAlert(responseWarnings, "");
    resultsSection.classList.add("hidden");
  }

  bodyInput.addEventListener("input", updateCharCounter);
  form.addEventListener("submit", handleSubmit);
  clearBtn.addEventListener("click", handleClear);
  refreshHealthBtn.addEventListener("click", fetchHealth);

  navToggle.addEventListener("click", () => {
    const expanded = navToggle.getAttribute("aria-expanded") === "true";
    navToggle.setAttribute("aria-expanded", String(!expanded));
    navLinks.classList.toggle("open");
  });

  navLinks.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
      navLinks.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("active"));
      link.classList.add("active");
      navLinks.classList.remove("open");
      navToggle.setAttribute("aria-expanded", "false");
    });
  });

  updateCharCounter();
  fetchHealth();
})();
