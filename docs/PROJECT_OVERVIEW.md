# Project Overview

**ESMS (Explainable Social Media Monitoring System)** is a multimodal mental health screening application designed to analyze user-submitted text posts, associated imagery, or combined text-image pairs.

## Core Objectives
1. **Multimodal Screening:** Integrate natural language signals (BERT embeddings) with visual signals (ResNet-50 embeddings) when both modalities are supplied, while gracefully supporting unimodal text or image fallback.
2. **Hierarchical Risk Triage:** Separate broad mental-health screening (`Normal` vs. `Disorder Detected`) from downstream sub-type classification (`Anxiety` vs. `Other Conditions`).
3. **Human-Readable Explanations:** Provide immediate confidence scores and lightweight runtime explainability indicators alongside Stage 2 outputs.
4. **Reproducible Deployment:** Package inference logic, architecture definitions, preprocessing tools, and test automation cleanly without coupling the application to raw training corpora.
