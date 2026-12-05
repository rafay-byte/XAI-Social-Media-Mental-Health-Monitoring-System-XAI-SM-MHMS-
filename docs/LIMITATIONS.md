# Limitations & Clinical Disclaimer

1. **Not a Clinical Diagnostic Tool:** ESMS is an academic research prototype designed for social media content screening. It must **never** be used as a substitute for professional psychological assessment, diagnosis, or crisis intervention.
2. **Heuristic Runtime Explainability:** The live Flask application computes lexicon-based keyword highlights and fixed visual cue categories (`src/explainability/heuristic_explainer.py`) rather than live gradient attribution (Grad-CAM++ / Integrated Gradients) or local LLM generation.
3. **Grouped Stage 2 Sub-Classification:** Stage 2 differentiates `Anxiety` vs. grouped `Other (Depression / Stress / Suicidal)` rather than separating all five conditions individually in the UI, due to high feature overlap across non-anxiety distress posts.
4. **Validation-Split Evaluation:** Reported validation metrics reflect `80/20` stratified validation splits and have not yet been benchmarked on external longitudinal or real-world clinical cohorts.
5. **External Web Font Reference:** `style.css` links Google Fonts (`Syne`, `Fira Code`, `Plus Jakarta Sans`) via HTTPS; offline deployments fall back gracefully to local system fonts.
