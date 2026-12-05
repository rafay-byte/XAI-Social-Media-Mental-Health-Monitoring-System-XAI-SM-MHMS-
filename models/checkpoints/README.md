# Local Model Checkpoints Directory

Binary model checkpoints are **strictly excluded from Git** due to file size limits and asset protection.

## Required Checkpoints for Live Inference

Place the following 6 files into this directory (`models/checkpoints/`) or configure `MODEL_DIR` in `.env`:

| Stage | Modality | Exact Expected Filename | Architecture Class | Approximate Size |
| :---: | :--- | :--- | :--- | :---: |
| Stage 1 | Text Only | `MB_BINARY.pt` | `BertClassifier` | ~417.7 MB |
| Stage 1 | Image Only | `RESNET_BINARY.pth` | `ResNetClassifier` | ~90.0 MB |
| Stage 1 | Multimodal | `MULTIMODAL_MB+RN.pth` | `MultimodalClassifier` | ~543.8 MB |
| Stage 2 | Text Only | `MB_2CLASS_FURTHER_IF_DISORDER.pt` | `BertClassifier` | ~417.7 MB |
| Stage 2 | Image Only | `RESNET_2CLASS_FURTHER_IF_DISORDER.pth` | `ResNetClassifier` | ~90.0 MB |
| Stage 2 | Multimodal | `MULTIMODAL_MB+RN_2CLASS.pth` | `MultimodalClassifier` | ~543.8 MB |

## Checkpoint Integrity Verification
Once obtained from the authorized team transfer channel, compute SHA-256 hashes locally before running inference:
```powershell
Get-FileHash models\checkpoints\*.pt*, models\checkpoints\*.pth -Algorithm SHA256
```
See [`docs/MODEL_WEIGHTS_GUIDE.md`](../../docs/MODEL_WEIGHTS_GUIDE.md) for setup and troubleshooting details.
