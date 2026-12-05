# Model Weights & Checkpoint Setup Guide

Model weights (~2.20 GB total) are stored outside Git version control. Follow this guide to configure them locally on another Windows or Linux machine.

## 1. Expected Checkpoints

Place all 6 files into `<repo_root>\models\checkpoints\` (or set `MODEL_DIR` in `.env` to your local folder):

| Variable / Role | Exact Filename | Expected Architecture |
| :--- | :--- | :--- |
| `resnet_binary` | `RESNET_BINARY.pth` | `ResNetClassifier` |
| `resnet_2class` | `RESNET_2CLASS_FURTHER_IF_DISORDER.pth` | `ResNetClassifier` |
| `bert_binary` | `MB_BINARY.pt` | `BertClassifier` |
| `bert_2class` | `MB_2CLASS_FURTHER_IF_DISORDER.pt` | `BertClassifier` |
| `multimodal_binary` | `MULTIMODAL_MB+RN.pth` | `MultimodalClassifier` |
| `multimodal_2class` | `MULTIMODAL_MB+RN_2CLASS.pth` | `MultimodalClassifier` |

## 2. Obtaining Weights (Authorized Collaborators Only)
- Obtain the weight archive from the private team transfer location (**[INSERT PRIVATE TEAM LINK / STORAGE LOCATION HERE]**).
- Verify file integrity before loading using `Get-FileHash <file> -Algorithm SHA256`.

## 3. Tokenizer Availability
- If `vocab.txt` is placed alongside the weights inside `MODEL_DIR`, ESMS loads the tokenizer completely offline.
- Otherwise, on first run, `transformers` downloads the standard `bert-base-uncased` tokenizer vocabulary from Hugging Face Hub into your local user cache.

## 4. Missing Checkpoints Behavior
If a checkpoint is missing when a classification request arrives, `src/app/app.py` returns HTTP `500` with a clear `FileNotFoundError` naming the exact missing path and directing you back to this guide.
For automated UI testing without weights, launch with `ESMS_TESTING_MOCK=true`.

## 5. Verifying Checkpoint Compatibility Locally
Once weights are placed locally, run:
```powershell
pytest tests/integration/test_checkpoint_compatibility.py -v
```
