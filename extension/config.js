/**
 * TruthLens AI Chrome Extension — Backend API Configuration
 * --------------------------------------------------------
 * Change API_BASE_URL in this single file to switch between local development
 * and your deployed Render backend.
 *
 * Remember to also add the production backend origin to "host_permissions" in
 * extension/manifest.json, and add "chrome-extension://<YOUR_EXTENSION_ID>"
 * to ALLOWED_ORIGINS on the Flask backend.
 */
window.TRUTHLENS_EXT_CONFIG = {
  API_BASE_URL: "http://127.0.0.1:5000",
  // Production example (Phase 7):
  // API_BASE_URL: "https://your-truthlens-backend.onrender.com",
};
