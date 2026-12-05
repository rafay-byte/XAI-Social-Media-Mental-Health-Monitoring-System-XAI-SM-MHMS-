# Classification Workflow

Every user submission passes through the deterministic routing flow implemented in `src/app/app.py`:

## 1. Modality Derivation (`_derive_mode`)
- **Text + Image present:** Routes to `"multimodal"` (`MultimodalClassifier`).
- **Image only present:** Routes to `"image"` (`ResNetClassifier`).
- **Text only present:** Routes to `"text"` (`BertClassifier`).

## 2. Two-Stage Decision Flow

```text
Input (Text / Image / Both)
   │
   ▼
[ Stage 1: Binary Screening ]
   ├── Label 0 -> "Normal" (Pipeline stops; displays confidence on /result)
   └── Label 1 -> "Mental Disorder Detected"
                     │
                     ▼  (User triggers "Further Classify")
               [ Stage 2: Disorder Sub-Classification ]
                     ├── Class 0 -> "Anxiety"
                     └── Class 1 -> "Other (Depression / Stress / Suicidal)"
                                       │
                                       ▼
                              /detailed + Heuristic XAI
```

Stage 2 cannot be invoked directly if Stage 1 predicted `Normal` (`/api/further_classify` returns HTTP `400`).
