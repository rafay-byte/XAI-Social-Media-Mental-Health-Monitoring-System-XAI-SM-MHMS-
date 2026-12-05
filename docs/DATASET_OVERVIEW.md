# Dataset Overview (Conceptual Taxonomy)

> **Privacy Notice:** Raw text corpora, original/generated social media imagery, and dataset preparation scripts are strictly excluded from this repository. This document describes only high-level task taxonomy.

## Modality Structure
The ESMS architecture models paired social media posts consisting of:
- **Text Modality:** User-authored social media statements covering mental health discussions and non-clinical everyday baseline statements.
- **Visual Modality:** Paired `224 x 224` RGB images semantically associated with each post's emotional context.

## Label Taxonomy Across Classification Stages

| Classification Task | Label Mapping Used by Deployed Pipeline |
| :--- | :--- |
| **Stage 1 (Binary Screening)** | `0`: **Normal** baseline<br>`1`: **Mental Disorder Detected** (grouped distress categories) |
| **Stage 2 (Disorder Sub-Type)** | `0`: **Anxiety**<br>`1`: **Other** (grouped *Depression*, *Stress*, and *Suicidal* categories) |

Early exploratory baselines examined a flat 5-class formulation (`Normal`, `Depression`, `Anxiety`, `Stress`, `Suicidal`), which exhibited severe class overlap across non-anxiety distress conditions and motivated the current two-stage hierarchical grouping.
