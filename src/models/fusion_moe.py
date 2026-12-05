import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from transformers import BertModel

from src.models.bert_classifier import _bert_cfg

BERT_DIM = 768
RESNET_DIM = 2048
HIDDEN_DROPOUT = 0.1


class _TextEncoder(nn.Module):
    """Text encoder matching training TextEncoder attribute layout."""

    def __init__(self):
        super().__init__()
        self.bert = BertModel(_bert_cfg())

    def forward(self, input_ids, attention_mask):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        return out.pooler_output, out.attentions


class _ImageEncoder(nn.Module):
    """ResNet-50 image encoder matching training ImageEncoder attribute layout."""

    def __init__(self):
        super().__init__()
        base = tv_models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x):
        return self.backbone(x).view(x.size(0), -1)


class MultimodalClassifier(nn.Module):
    """Bidirectional Cross-Attention + Top-K=2 Mixture of Experts classifier."""

    def __init__(self, num_classes=2, n_experts=4, top_k=2, n_heads=8):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.num_classes = num_classes

        self.te = _TextEncoder()
        self.ie = _ImageEncoder()
        self.img_proj = nn.Linear(RESNET_DIM, BERT_DIM)

        self.ca_ti = nn.MultiheadAttention(
            BERT_DIM, n_heads, dropout=0.1, batch_first=True
        )
        self.ca_it = nn.MultiheadAttention(
            BERT_DIM, n_heads, dropout=0.1, batch_first=True
        )
        self.norm1 = nn.LayerNorm(BERT_DIM)
        self.norm2 = nn.LayerNorm(BERT_DIM)

        self.router = nn.Linear(BERT_DIM * 2, n_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(BERT_DIM * 2, 512),
                    nn.GELU(),
                    nn.Dropout(HIDDEN_DROPOUT),
                    nn.Linear(512, num_classes),
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, iids, amask, img):
        tf_raw, _bert_attns = self.te(iids, amask)
        ip_raw = self.img_proj(self.ie(img))

        t = tf_raw.unsqueeze(1)
        i = ip_raw.unsqueeze(1)

        ta, _ = self.ca_ti(query=t, key=i, value=i)
        ia, _ = self.ca_it(query=i, key=t, value=t)

        out_t = self.norm1(t.squeeze(1) + ta.squeeze(1))
        out_i = self.norm2(i.squeeze(1) + ia.squeeze(1))

        fused = torch.cat([out_t, out_i], dim=1)

        router_probs = F.softmax(self.router(fused), dim=-1)
        top_k_vals, top_k_idx = router_probs.topk(self.top_k, dim=-1)
        top_k_weights = top_k_vals / (
            top_k_vals.sum(dim=-1, keepdim=True) + 1e-8
        )

        output = torch.zeros(
            fused.size(0), self.num_classes, device=fused.device
        )
        for ki in range(self.top_k):
            for ei in range(self.n_experts):
                mask = top_k_idx[:, ki] == ei
                if mask.any():
                    output[mask] += (
                        top_k_weights[mask, ki].unsqueeze(1)
                        * self.experts[ei](fused[mask])
                    )
        return output
