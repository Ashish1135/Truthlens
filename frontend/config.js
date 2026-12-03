/**
 * TruthLens AI Dashboard Configuration
 * ------------------------------------
 * Configure API_BASE_URL in this single file for separate frontend or
 * production deployment (e.g., "https://truthlens-api.onrender.com").
 *
 * When served directly by Flask on the same origin (http://127.0.0.1:5000/),
 * API_BASE_URL resolves to "" (same-origin relative requests).
 * When opened from a separate local static server or file://, it defaults to
 * "http://127.0.0.1:5000".
 */
window.TRUTHLENS_CONFIG = {
  API_BASE_URL:
    window.location.protocol === "file:" ||
    ((window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") &&
      window.location.port !== "5000")
      ? "http://127.0.0.1:5000"
      : "",
};
