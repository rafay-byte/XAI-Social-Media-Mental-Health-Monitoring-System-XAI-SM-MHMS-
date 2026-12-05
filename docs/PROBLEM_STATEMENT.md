# Problem Statement

Social media users frequently express psychological distress through combinations of informal text (slang, negations, emojis, abbreviations) and visual imagery. Automated analysis faces three practical challenges:

1. **Modality Limitations:** Unimodal classifiers miss context when an ambiguous caption is paired with an expressive image, or vice versa.
2. **Class Overlap & Imbalance:** Fine-grained disorder categories (such as depression, stress, and suicidal ideation) exhibit severe overlap in text features and high visual heterogeneity compared to healthy baseline content, degrading naive multi-class accuracy.
3. **Lack of Transparency:** Black-box confidence percentages without interpretable cues provide limited utility for human review.

ESMS addresses these challenges through a **two-stage hierarchical formulation** paired with a **Cross-Modal Attention + Mixture of Experts** architecture and runtime indicator reporting.
