# Future Work

1. **Live Attribution Integration in Web UI:** Integrate dataset-free single-sample `Grad-CAM++` overlays (ResNet-50 `layer4`) and `Captum LayerIntegratedGradients` token attributions directly into `/api/further_classify` and `/detailed`.
2. **Fine-Grained Multi-Class Disambiguation:** Expand Stage 2 classification with ordinal severity estimation or specialized sub-heads distinguishing *Depression*, *Stress*, and *Suicidal Ideation* safely.
3. **REST API Authentication & Rate Limiting:** Add token-based API authentication, upload size validation, and automatic scheduled cleanup of `src/app/tmp_uploads/`.
4. **External Generalization Benchmarking:** Evaluate checkpoint calibration and calibration errors across external multi-platform datasets with human clinical review.
5. **Containerization:** Package `src/app/` into a lightweight Docker image with explicit CPU/CUDA environment targets.
