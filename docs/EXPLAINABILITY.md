# Explainability Architecture (`ESMS XAI`)

It is essential to distinguish between what executes **at runtime inside the Flask application** and what was evaluated separately in **offline academic research**:

---

## 1. Implemented Runtime Explainability (`src/explainability/heuristic_explainer.py`)
Used live by `src/app/app.py` when rendering Stage 2 results on `/detailed` (and `/api/xai_keywords`):

- **Text Keyword Scoring (`build_xai`):**
  - Tokenizes up to the first `30` whitespace-separated words.
  - Matches tokens against a curated mental-health lexicon (`MENTAL_KEYWORDS`, assigning importance `0.95` to exact hits and bounded heuristic baseline scores between `0.05` and `0.45` to non-lexicon words).
  - Returns the top `10` ranked tokens for chip visualization on `/detailed`.
- **Visual Reference Cues:**
  - When an image was submitted, returns fixed domain reference cue categories (`Facial expression cues`, `Color / brightness tone`, `Contextual scene background`, `Foreground object presence`).
  - When only text was submitted (`has_image=False`), returns an empty image feature list.

> **Transparency Note:** The live Flask server executes this lightweight **heuristic** explainer so Stage 2 responses remain fast on CPU/single-GPU hardware. It does **not** run backpropagation attribution or an LLM (such as Mistral-7B) at inference time.

---

## 2. Offline Research Explainability Methodology (Conceptual Summary)
Separate from the web application, offline academic research explored post-hoc neural attribution methods on held-out experimental splits (private scripts excluded from this repository):
- **Integrated Gradients (Captum):** Token-level and pixel-level path attribution comparing positive vs. negative feature contributions to classification logits.
- **Grad-CAM++:** Class-discriminative spatial heatmaps over ResNet-50's final convolutional block (`layer4`) highlighting salient image regions.
- **SHAP Feature Summaries:** Global region/semantic importance visualizations across correctly classified and misclassified evaluation subsets.

Integrating real-time Grad-CAM++ and Integrated Gradients directly into the Flask UI is tracked in [`FUTURE_WORK.md`](FUTURE_WORK.md).
