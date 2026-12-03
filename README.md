# TruthLens AI

TruthLens AI is a news-article analysis system combining:
1. **ML Writing-Pattern Classifier (ISOT-trained TF-IDF + Logistic Regression)** — classifies whether an article's phrasing resembles the `Real` (Reuters) or `Fake` (unreliable-site) articles in the ISOT dataset.
2. **Groq AI Claim Analysis** — extracts potentially checkable claims, explains them in plain language, separates factual assertions from opinions, and flags unsupported or sensational statements.
3. **Evidence Retrieval Status** — explicitly reports retrieval status (`"Evidence retrieval not configured."` in Phase 4) without fabricating sources, citations, or URLs.

These three outputs are kept strictly separate and are never merged into a single score.

---

## Project Structure (Phase 3 + Phase 4)

- `data/` — Original ISOT CSVs (`True.csv`, `Fake.csv`), audit reports, and `excluded_articles.csv`
- `training/` — Phase 3 data preparation (`data_utils.py`), training (`train_models.py`), diagnostics, and synthetic tests
- `models/` — Saved Phase 3 model artefacts (`best_model.pkl`, `tfidf_vectorizer.pkl`, `evaluation_results.json`, `model_selection.json`, `generalization_results.json`)
- `backend/` — Flask REST API (`app.py`), ML inference wrapper (`ml_service.py`), and Groq SDK wrapper (`groq_service.py`)
- `frontend/` — Responsive web dashboard (`index.html`, `styles.css`, `app.js`, `config.js`)
- `extension/` — Manifest V3 Chrome extension (`manifest.json`, `config.js`, `content.js`, `popup.html`, `popup.css`, `popup.js`)
- `render.yaml` — Render Free-tier Python web service blueprint (`gunicorn --workers 1 --threads 2 --timeout 120 backend.app:app`)
- `tests/` — Automated backend, dashboard, extension, and deployment tests (`test_backend.py`, `test_dashboard.py`, `test_extension.py`, `test_deployment.py`)

---

## Local Setup (Windows PowerShell)

### 1. Create / activate virtual environment
```powershell
cd "C:\Users\Ashish\OneDrive\Desktop\Truth lens\truthlens-ai"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install backend dependencies
```powershell
pip install -r requirements.txt
```
> Keep `scikit-learn==1.9.1` aligned with the version used to train `models/best_model.pkl`.

### 3. Configure `GROQ_API_KEY`
Copy `.env.example` to `.env` (never commit `.env`):
```powershell
Copy-Item .env.example .env
```
Edit `.env` or set the environment variable in your current PowerShell session:
```powershell
$env:GROQ_API_KEY = "your_actual_groq_api_key"
```
If `GROQ_API_KEY` is omitted, the backend still starts and serves ML predictions while reporting `ai_claim_analysis.status = "unavailable"`.

### 4. Run the Flask server and Web Dashboard locally
```powershell
python backend\app.py
```
Open the dashboard at `http://127.0.0.1:5000/`.
> **Note:** If you already had an older Flask process running on port `5000` before Phase 5 was added, restart it (`Ctrl+C`, then `python backend\app.py`) so `/` serves `frontend/index.html`. Alternatively, you can serve `frontend/` separately on `http://127.0.0.1:5173/` with `python -m http.server 5173 -d frontend` while Flask runs on `:5000`.
> For production deployment, set `API_BASE_URL` in `frontend/config.js` to your deployed backend URL.

---

## Testing the API (Windows PowerShell)

### Test `GET /health`
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/health" -Method Get | ConvertTo-Json -Depth 5
```

### Test `POST /api/analyze`
```powershell
$body = @{
    title = "Senate committee advances infrastructure bill after debate"
    body  = "Lawmakers voted on Tuesday to advance a bipartisan infrastructure funding measure after committee hearings examining regional transit grants, bridge repairs, and multi-year budget projections."
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/analyze" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

### Run automated tests (no live Groq API calls)
```powershell
python -m unittest discover -s tests -v
```

---

## Render Deployment (Free Python Web Service)

`render.yaml` is preconfigured for Render's 512 MB Free tier:
- **Python Version:** `3.11.9` (`PYTHON_VERSION`)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120 backend.app:app`
- **Health Check Path:** `/health`
- **Environment Variables:** `GROQ_API_KEY` (secret), `GROQ_MODEL=openai/gpt-oss-120b`, `ALLOWED_ORIGINS` (comma-separated explicit origins, e.g. `https://<service>.onrender.com,chrome-extension://<EXTENSION_ID>`), `FLASK_DEBUG=false`

> After deploying to Render, switch the Chrome extension in two files (`extension/config.js` `API_BASE_URL` and `extension/manifest.json` `host_permissions` with your exact `https://<service>.onrender.com/*` origin) and reload the extension in `chrome://extensions`. See `extension/README.md` for details.

---

## ML Model Limitations (Important)

- **Style/topic resemblance, not factual truth:** The ML model is a TF-IDF + Logistic Regression classifier (`C=25.0`) trained on the ISOT dataset (`True.csv` = Reuters wire news, `Fake.csv` = unreliable web outlets). Its prediction reflects linguistic similarity to those sources' writing styles and topics—not whether a claim is factually true.
- **Test accuracy is not per-article certainty:** Although the model achieves `98.78%` accuracy (`0.9877` macro-F1) on the held-out ISOT split (`n=7,643`), that number must not be presented as `98%` certainty that an arbitrary real-world article is true or fake.
- **Distribution & publisher shift:** In `models/generalization_results.json`, holding out `Real / politicsNews` drops macro-F1 to `0.4889` (`Real` recall `0.3333`), demonstrating sensitivity to unseen topics and publishers.
- **Groq AI is not independent evidence:** Groq's claim breakdown helps readers inspect assertions and rhetoric, but it is a language model—not a live fact-checking database or external citation source.
