# Model Overview

ESMS deploys three PyTorch neural network classes defined modularly under `src/models/`:

## 1. Text Classifier (`src/models/bert_classifier.py`)
- **Backbone:** 12-layer BERT-uncased configuration (`vocab_size=30522`, `hidden_size=768`, `num_attention_heads=12`, `intermediate_size=3072`, `max_position_embeddings=512`).
- **Head:** Pooler representation (`768-d`) mapped via `nn.Linear(768, 2)`.
- **Role:** Handles `text`-only inference in both Stage 1 and Stage 2.

## 2. Image Classifier (`src/models/resnet_classifier.py`)
- **Backbone:** ResNet-50 convolutional feature extractor (architecture initialized with `weights=None` prior to loading trained checkpoints).
- **Head:** Replaces default ImageNet head with `nn.Linear(2048, 2)`.
- **Role:** Handles `image`-only inference on `224 x 224` normalized RGB images in Stage 1 and Stage 2.

## 3. Multimodal MoE Classifier (`src/models/fusion_moe.py`)
- **Text Encoder (`_TextEncoder`):** Returns BERT `pooler_output` (`[B, 768]`) and attention tensors.
- **Image Encoder (`_ImageEncoder`):** Strips ResNet-50 `fc` layer (`[B, 2048]`) and projects via `img_proj` (`2048 -> 768`).
- **Bidirectional Cross-Attention:**
  - `ca_ti`: `nn.MultiheadAttention(768, num_heads=8, dropout=0.1, batch_first=True)` where text queries image features.
  - `ca_it`: symmetric attention where image queries text features.
  - Residual + LayerNorm (`norm1`, `norm2`) applied to produce `[B, 768]` refined embeddings for each branch, concatenated into a `[B, 1536]` fused vector.
- **Top-K Mixture of Experts (MoE):**
  - `router`: `nn.Linear(1536, 4)` + softmax gating choosing the **top-2 (`top_k=2`) experts** dynamically per input, re-normalizing top-2 routing weights to sum to `1.0`.
  - `experts`: `4` parallel MLP heads (`Linear(1536, 512) -> GELU -> Dropout(0.1) -> Linear(512, 2)`).
