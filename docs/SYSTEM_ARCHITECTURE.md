# System Architecture

ESMS is organized around a modular Python backend (`src/`) serving a lightweight Jinja2/CSS frontend via Flask.

## Architectural Layers

```text
  Browser Client (HTML5 / Inline JS / Dark-Light CSS)
         │
         ├── GET  /                     -> index.html
         ├── GET  /select               -> select.html
         ├── GET  /unimodal             -> unimodal.html
         ├── GET  /multimodal           -> multimodal.html
         ├── POST /api/classify         -> Stage 1 Binary Inference -> /result (result.html)
         ├── POST /api/further_classify -> Stage 2 Subtype + XAI  -> /detailed (detailed.html)
         └── GET  /api/xai_keywords     -> Session XAI JSON endpoint
         │
         ▼
  Flask Application Controller (src/app/app.py)
         │
         ├── Configuration (.env / MODEL_DIR / FLASK_SECRET_KEY)
         ├── PyTorch Model Definitions (src/models/)
         ├── Heuristic Runtime Explainer (src/explainability/)
         └── Local Checkpoint Store (models/checkpoints/, gitignored)
```

## Runtime Model Caching
To eliminate repeated cold-start latency, `_cache` inside `src/app/app.py` lazily loads each PyTorch model once on first request for that modality/stage and reuses the in-memory `eval()` instance across subsequent HTTP requests.

## Session State Handling
Predictions from `/api/classify` (submitted text, uploaded image path under `tmp_uploads/`, derived modality, binary label, and confidence) are stored inside Flask's signed cookie session so `/api/further_classify` can immediately evaluate Stage 2 when `binary_label == 1`.
