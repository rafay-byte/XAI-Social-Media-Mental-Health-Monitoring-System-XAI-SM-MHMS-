import torch

from src.models.bert_classifier import BertClassifier
from src.models.resnet_classifier import ResNetClassifier
from src.models.fusion_moe import MultimodalClassifier
from src.explainability.heuristic_explainer import build_xai


def test_bert_classifier_forward_shape():
    model = BertClassifier(num_classes=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (1, 16))
    attention_mask = torch.ones((1, 16), dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert logits.shape == (1, 2)


def test_resnet_classifier_forward_shape():
    model = ResNetClassifier(num_classes=2)
    model.eval()
    img = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(img)
    assert logits.shape == (1, 2)


def test_multimodal_classifier_forward_shape():
    model = MultimodalClassifier(num_classes=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (1, 16))
    attention_mask = torch.ones((1, 16), dtype=torch.long)
    img = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(input_ids, attention_mask, img)
    assert logits.shape == (1, 2)


def test_heuristic_explainer_with_and_without_image():
    res_with_img = build_xai("Feeling anxious and hopeless today", "Anxiety", has_image=True)
    assert res_with_img["disorder"] == "Anxiety"
    assert len(res_with_img["top_words"]) > 0
    assert len(res_with_img["image_features"]) == 4

    res_text_only = build_xai("Feeling anxious today", "Anxiety", has_image=False)
    assert res_text_only["image_features"] == []
