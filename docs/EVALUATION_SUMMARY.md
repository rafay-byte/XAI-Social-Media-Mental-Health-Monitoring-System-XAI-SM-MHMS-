# Evaluation Summary

The metrics below report verified validation outcomes traced directly to logged Excel evaluation workbooks on **80/20 stratified validation splits** (`random_state=42`).

## Important Methodological Caveats
- All scores represent **validation split performance** rather than an independent blind clinical test set.
- Stage 1 (Binary Equal/Matched), Stage 1 (Binary IHT), Stage 2 (Disorder-Only), and 3-Class Fusion use **different class definitions and sample distributions**; direct cross-row F1 comparison across different tasks is invalid.
- All Precision, Recall, and F1 figures below are **macro-averaged** across the evaluated classes of that specific task.

---

## Verified High-Level Summary Metrics

| Task / Pipeline | Model Architecture | Evaluation Dataset / Split Basis | Best Epoch | Val Accuracy | Macro Val F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Stage 1 Binary** *(Matched Equal)* | Multimodal MoE (`BERT + ResNet-50`, Top-K=2) | 80/20 stratified validation split (`Normal` vs. `Disorder`) | 6 | **96.25%** | **96.25%** |
| Stage 1 Baseline *(Matched Equal)* | MentalBERT Unimodal | Same 80/20 validation split | 2 | 96.05% | 96.05% |
| Stage 1 Baseline *(Matched Equal)* | ResNet-50 Unimodal | Same 80/20 validation split | 5 | 88.07% | 88.06% |
| **Stage 1 Binary** *(IHT Undersampled)* | Cross-Modal Attention (`BERT + ResNet-50`) | 80/20 stratified validation split (`Normal` vs. `Disorder`) | 7 | **97.13%** | **95.61%** |
| Stage 1 Baseline *(IHT Undersampled)* | MentalBERT Unimodal | Same IHT 80/20 validation split | 6 | 96.74% | 95.00% |
| Stage 1 Baseline *(IHT Undersampled)* | ResNet-50 Unimodal | Same IHT 80/20 validation split | 16 | 89.70% | 89.69% |
| **Stage 2 Sub-Type** *(Disorder Only)* | Multimodal MoE (`BERT + ResNet-50`, Top-K=2) | 80/20 stratified validation split (`Anxiety` vs. `Dep/Str/Sui`) | 4 | **94.81%** | **94.04%** |
| Stage 2 Baseline *(Disorder Only)* | MentalBERT Unimodal | Same 2-class 80/20 validation split | 4 | 94.23% | 93.45% |
| Stage 2 Baseline *(Disorder Only)* | ResNet-50 Unimodal | Same 2-class 80/20 validation split | 12 | 76.35% | 71.47% |
| **Research 3-Class** *(Reference Only)* | Cross-Modal Attention (`BERT + ResNet-50`) | 80/20 stratified validation split (`Normal` / `Anxiety` / `Other`) | 7 | **93.07%** | **92.42%** |

## Key Takeaways
1. Text signals (`MentalBERT`) consistently provide stronger discrimination than standalone visual features (`ResNet-50`), especially when distinguishing internal disorder sub-types.
2. Multimodal fusion (`MoE` and `Cross-Modal Attention`) improves macro F1 and accuracy over both standalone modalities within each matched split.
