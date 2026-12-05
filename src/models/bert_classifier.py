from transformers import BertConfig, BertModel
import torch.nn as nn


def _bert_cfg():
    return BertConfig(
        vocab_size=30522,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=512,
        type_vocab_size=2,
    )


class BertClassifier(nn.Module):
    """BERT text-only binary classifier."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.bert = BertModel(_bert_cfg())
        self.out = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        pooled = self.bert(
            input_ids=input_ids, attention_mask=attention_mask
        ).pooler_output
        return self.out(pooled)
