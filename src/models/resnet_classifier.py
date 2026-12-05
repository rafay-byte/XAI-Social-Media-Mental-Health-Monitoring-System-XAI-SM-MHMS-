import torch.nn as nn
import torchvision.models as tv_models


class ResNetClassifier(nn.Module):
    """ResNet-50 image-only binary classifier."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.model = tv_models.resnet50(weights=None)
        self.model.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        return self.model(x)
