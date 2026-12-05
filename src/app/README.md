# ESMS Web Application (`src/app/`)

Flask web interface and inference server for the **Explainable Social Media Monitoring System (ESMS)**.

## Structure

```text
src/app/
├── app.py                  <- Flask backend (two-stage inference + heuristic XAI)
├── run.bat                 <- Windows launcher (runs from repository root)
├── requirements-app.txt    <- Core Flask + PyTorch + Transformers dependencies
├── templates/              <- Jinja2 frontend templates (7 pages)
├── static/css/style.css    <- Dark/light theme stylesheet
└── tmp_uploads/            <- Temporary upload scratch folder (.gitkeep only)
```

## Configuration

Copy `.env.example` in the repository root to `.env` if you want to customize settings:

- `FLASK_ENV`: `development` (default) or `production`. In production, `FLASK_SECRET_KEY` is required.
- `MODEL_DIR`: Optional directory path containing the 6 checkpoint files. Defaults to `<repo_root>/models/checkpoints`.
- `ESMS_TESTING_MOCK`: Set to `true` only for automated UI tests without weights.

## How to Run (From Repository Root)

```powershell
python -m src.app.app
```

Then open: `http://127.0.0.1:5000`
