import os
import pytest
import torch

from src.models.bert_classifier import BertClassifier
from src.models.resnet_classifier import ResNetClassifier
from src.models.fusion_moe import MultimodalClassifier


CKPT_DIR = (
    os.getenv("TEST_CHECKPOINT_DIR")
    or os.getenv("MODEL_DIR")
    or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "checkpoints")
    )
)

EXPECTED_FILES = {
    "resnet_binary": ("RESNET_BINARY.pth", ResNetClassifier),
    "resnet_2class": ("RESNET_2CLASS_FURTHER_IF_DISORDER.pth", ResNetClassifier),
    "bert_binary": ("MB_BINARY.pt", BertClassifier),
    "bert_2class": ("MB_2CLASS_FURTHER_IF_DISORDER.pt", BertClassifier),
    "multimodal_binary": ("MULTIMODAL_MB+RN.pth", MultimodalClassifier),
    "multimodal_2class": ("MULTIMODAL_MB+RN_2CLASS.pth", MultimodalClassifier),
}


def _all_weights_present():
    return all(os.path.isfile(os.path.join(CKPT_DIR, fname)) for fname, _ in EXPECTED_FILES.values())


def _strip_prefix(sd, prefix):
    return {(k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in sd.items()}


@pytest.mark.skipif(
    not _all_weights_present(),
    reason="Local model checkpoints absent; place weights in models/checkpoints/ or set TEST_CHECKPOINT_DIR to run.",
)
def test_extracted_models_load_real_checkpoints_without_missing_keys():
    """Verify extracted src/models/ classes load all 6 checkpoints cleanly and produce finite logits."""
    torch.manual_seed(42)
    dummy_ids = torch.randint(0, 1000, (1, 16))
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    dummy_img = torch.randn(1, 3, 224, 224)

    for key, (fname, cls) in EXPECTED_FILES.items():
        path = os.path.join(CKPT_DIR, fname)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt

        model = cls(num_classes=2)
        truly_missing = []
        unexpected = []
        for attempt_sd in [sd, _strip_prefix(sd, "module."), _strip_prefix(sd, "model.")]:
            missing, unexpected = model.load_state_dict(attempt_sd, strict=False)
            truly_missing = [k for k in missing if "num_batches_tracked" not in k]
            if len(truly_missing) == 0:
                break

        assert len(truly_missing) == 0, f"{key} missing keys: {truly_missing}"
        assert len(unexpected) == 0, f"{key} unexpected keys: {unexpected}"

        model.eval()
        with torch.no_grad():
            if "resnet" in key:
                out = model(dummy_img)
            elif "bert" in key:
                out = model(dummy_ids, dummy_mask)
            else:
                out = model(dummy_ids, dummy_mask, dummy_img)

        assert out.shape == (1, 2)
        assert torch.isfinite(out).all()
