# TruthLens AI — Chrome Extension (Manifest V3)

Analyze news articles or selected webpage text directly from Chrome using the TruthLens AI Flask backend (`GET /health` and `POST /api/analyze`).

---

## 1. Files

- `manifest.json` — Manifest V3 configuration (`activeTab`, `scripting`, backend host permissions)
- `config.js` — Single file to configure `API_BASE_URL` (local `http://127.0.0.1:5000` vs. production Render URL)
- `content.js` — On-demand article & selection extractor (excludes nav, menus, ads, sidebars, comments, footers)
- `popup.html`, `popup.css`, `popup.js` — Compact popup UI for selection/article preview and 3-section analysis results

---

## 2. Permissions & Security

- **`activeTab`:** Grants temporary read access only to the active tab after you click the TruthLens toolbar icon. No broad `<all_urls>` host permission is requested.
- **`scripting`:** Executes `content.js` on demand when the popup opens—no background tracking, browsing history collection, or automatic page transmission.
- **`host_permissions` (`http://127.0.0.1:5000/*`, `http://localhost:5000/*`):** Allows the popup to call the Flask backend only. All `GROQ_API_KEY` usage stays strictly server-side.

---

## 3. Load Unpacked Extension in Chrome

1. Start the Flask backend locally:
   ```powershell
   cd "C:\Users\Ashish\OneDrive\Desktop\Truth lens\truthlens-ai"
   .\venv\Scripts\Activate.ps1
   python backend\app.py
   ```
2. Open Chrome and navigate to:
   ```text
   chrome://extensions
   ```
3. Enable **Developer mode** (top-right toggle).
4. Click **Load unpacked** and select:
   ```text
   C:\Users\Ashish\OneDrive\Desktop\Truth lens\truthlens-ai\extension
   ```
5. Copy the **Extension ID** shown on the TruthLens AI card (for example, `abcdefghijklmnopqrstuvwxyzabcdef`).

---

## 4. Configure Backend CORS (Required, No Wildcards)

TruthLens uses explicit origin allow-listing via `ALLOWED_ORIGINS` in `.env` (never `*` wildcard).

1. Open `.env` in the project root (`truthlens-ai/.env`) and include your extension origin alongside your dashboard origins:
   ```env
   ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:5000,http://127.0.0.1:5000,http://localhost:5173,http://127.0.0.1:5173,chrome-extension://YOUR_EXTENSION_ID
   ```
2. Restart Flask (`Ctrl+C`, then `python backend\app.py`) so the updated `.env` is loaded.
3. **If the extension ID changes during development** (e.g., if removed and reloaded from a different path), copy the new ID from `chrome://extensions`, update `ALLOWED_ORIGINS` in `.env`, and restart Flask.

---

## 5. Switching Between Local and Deployed Backend (2-File Switchover)

Keep `extension/config.js` and `extension/manifest.json` on `http://127.0.0.1:5000` for local development. After deploying the backend to Render (for example, `https://truthlens-ai.onrender.com`):

1. **`extension/config.js`** — Update `API_BASE_URL` to your exact Render URL:
   ```js
   window.TRUTHLENS_EXT_CONFIG = {
     API_BASE_URL: "https://truthlens-ai.onrender.com",
   };
   ```
2. **`extension/manifest.json`** — Add your exact Render domain to `host_permissions` (never `<all_urls>` or `*://*/*`):
   ```json
   "host_permissions": [
     "https://truthlens-ai.onrender.com/*"
   ]
   ```
3. **Render Environment Variable (`ALLOWED_ORIGINS`)** — Add both your Render dashboard URL and extension origin (no `*` wildcards):
   ```env
   https://truthlens-ai.onrender.com,chrome-extension://YOUR_EXTENSION_ID
   ```
4. Reload the unpacked extension in `chrome://extensions`.
