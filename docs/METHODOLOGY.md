# Methodology Overview

Rather than forcing a single flat classifier to distinguish all fine-grained conditions simultaneously, ESMS uses a structured decision hierarchy combined with specialized cross-modal representation learning:

1. **Hierarchical Problem Decomposition:**
   - First distinguish broad mental-health distress signals from baseline everyday posts (Binary Stage 1).
   - Isolate broad multi-condition overlap by distinguishing `Anxiety` from grouped `Other (Depression / Stress / Suicidal)` distress signals when Stage 1 flags a positive case (Stage 2).
2. **Modality-Specific Pre-trained Backbones:**
   - **Text Backbone:** Transformer encoder based on BERT-uncased architecture (`768-d` pooler representation + attention outputs).
   - **Image Backbone:** ResNet-50 convolutional backbone (`2048-d` pooled feature map projected linearly to `768-d`).
3. **Adaptive Multimodal Fusion:**
   - Text and image embeddings attend to each other bidirectionally before conditional routing through specialized Mixture of Experts (MoE) classification heads.
4. **Offline Class Imbalance & Representation Studies:**
   - ResNet/image-level imbalance strategies (including Instance Hardness Threshold comparisons) informed model development; training pipelines and raw datasets are excluded from this repository.
