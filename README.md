# XAI Social Media Mental Health Monitoring System (XAI-SM-MHMS)

### An Explainable Multimodal AI System for Social Media Mental Health Monitoring

An AI-powered system designed to analyze textual and visual social media content using Natural Language Processing (NLP), Computer Vision (CV), and multimodal learning. The system combines automated classification with heuristic explainability to provide interpretable insights into potentially concerning mental-health-related content.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Problem Statement](#2-problem-statement)
- [3. Project Objectives](#3-project-objectives)
- [4. Key Features](#4-key-features)
- [5. Application Interface](#5-application-interface)
- [6. Input Examples](#6-input-examples)
- [7. System Architecture](#7-system-architecture)
- [8. Classification Workflow](#8-classification-workflow)
- [9. Models and Technologies](#9-models-and-technologies)
- [10. Explainable AI](#10-explainable-ai)
- [11. Evaluation Results](#11-evaluation-results)
- [12. Project Structure](#12-project-structure)
- [13. Installation and Setup](#13-installation-and-setup)
- [14. Model Weights](#14-model-weights)
- [15. Testing and Verification](#15-testing-and-verification)
- [16. Data Privacy and Security](#16-data-privacy-and-security)
- [17. Limitations](#17-limitations)
- [18. Future Improvements](#18-future-improvements)
- [19. Documentation](#19-documentation)
- [20. Disclaimer](#20-disclaimer)
- [21. Acknowledgements](#21-acknowledgements)

---

## 1. Project Overview

The **XAI Social Media Mental Health Monitoring System (XAI-SM-MHMS)** is a multimodal artificial intelligence project developed to explore how textual and visual information from social media can be analyzed to identify patterns potentially associated with mental health concerns.

People frequently communicate their emotions, experiences, and personal situations through social media posts. These posts may contain useful contextual information in both written text and accompanying images.

Analyzing only one modality may overlook information available in the other. XAI-SM-MHMS therefore incorporates text analysis, image analysis, and multimodal processing within a unified application.

The system uses deep learning models to process user-provided content and follows a two-stage classification workflow. It also provides heuristic explanations to make selected aspects of the prediction process more understandable.

The project combines:

- Natural Language Processing.
- Transformer-based text classification.
- Deep learning-based image classification.
- Multimodal feature processing and fusion.
- Two-stage classification.
- Explainable AI techniques.
- A Flask-based web application.

The project is intended as an academic and technical demonstration of multimodal AI for mental-health-related content analysis.

## 2. Problem Statement

Social media contains large amounts of textual and visual information that may express emotional states, personal experiences, and psychological concerns.

However, analyzing this information presents several challenges:

1. **Textual complexity:** Social media language often contains informal expressions, abbreviations, context-dependent meanings, and emotional language.
2. **Visual information:** Images may provide additional context that cannot be obtained from text alone.
3. **Multimodal relationships:** Text and images may complement each other, requiring methods that can process information from both sources.
4. **Interpretability:** Deep learning predictions can be difficult to understand without additional explanation mechanisms.
5. **Classification reliability:** Mental-health-related content requires careful interpretation and must not be treated as a clinical diagnosis.

XAI-SM-MHMS explores these challenges through an integrated multimodal classification system with an accompanying explanation interface.

## 3. Project Objectives

The main objectives are:

- Develop a system for analyzing social media-style textual content.
- Incorporate image-based information into the analysis workflow.
- Explore multimodal learning and feature-fusion techniques.
- Implement a structured two-stage classification pipeline.
- Provide an interactive web interface for submitting content and viewing results.
- Integrate heuristic explainability into the prediction interface.
- Evaluate different model configurations using appropriate classification metrics.
- Maintain a modular architecture that supports future development.

## 4. Key Features

| Feature | Description |
|---|---|
| Text analysis | Processes textual input using transformer-based NLP models |
| Image analysis | Processes image input using deep learning-based visual models |
| Multimodal processing | Supports combined text and image input |
| Two-stage classification | Separates initial binary classification from the subsequent detailed result workflow |
| Explainability | Provides heuristic keyword-based explanations |
| Interactive interface | Flask-based web application |
| Prediction visualization | Displays classification results through the GUI |
| Modular architecture | Separates application, model, preprocessing, and explainability components |
| Evaluation documentation | Provides experiment-specific performance summaries |

---

## 5. Application Interface

The following screenshots were captured from the locally executed application. They demonstrate the actual interface and its main workflows.

### 5.1 Home Page

The landing page introduces the system and provides access to its analysis functionality.

![XAI-SM-MHMS Homepage](assets/readme/screenshots/01-homepage.png)

### 5.2 Modality Selection

Users can select the type of content they want to analyze.

![Modality Selection](assets/readme/screenshots/02-mode-selection.png)

### 5.3 Text Input Interface

The text interface allows users to submit textual content for analysis.

![Text Input Interface](assets/readme/screenshots/03-text-input.png)

### 5.4 Image Upload Interface

The image interface provides an upload workflow for visual input.

![Image Upload Interface](assets/readme/screenshots/04-image-upload.png)

### 5.5 Multimodal Input Interface

The multimodal interface allows textual and visual information to be submitted together.

![Multimodal Input Interface](assets/readme/screenshots/05-multimodal-input.png)

### 5.6 Prediction Results

The result page displays the initial classification output.

![Prediction Results](assets/readme/screenshots/06-prediction-result.png)

### 5.7 Detailed Results and Explainability

The detailed interface presents the subsequent classification information and heuristic explanation.

![Detailed Results and Explainability](assets/readme/screenshots/07-detailed-explainability.png)

---

## 6. Input Examples

This section illustrates the types of input used to demonstrate the processing pipeline.

### 6.1 Text Input

The application accepts textual content through its text-analysis interface.

A synthetic example:

> I have been feeling overwhelmed recently, and it has become difficult to concentrate on my daily activities.

The text-processing component prepares the input for the relevant classification model.

### 6.2 CSV Demonstration

A small synthetic CSV example is provided for demonstrating the preprocessing workflow.

**File:** [`text-input-example.csv`](assets/readme/examples/text-input-example.csv)

The example contains synthetic demonstration records. It is not a copy of the original training dataset.

The CSV is provided as a preprocessing demonstration and should not be interpreted as evidence that the Flask GUI supports direct CSV upload.

### 6.3 Image Input

The image-processing workflow accepts visual content through the image upload interface.

The following images are synthetic illustrations created for the public project documentation. They are not original training-dataset samples.

<details>
<summary>View synthetic image examples</summary>

**Example 1**

![Synthetic Image Example 1](assets/readme/images/sample-calm-daylight.jpg)

**Example 2**

![Synthetic Image Example 2](assets/readme/images/sample-rainy-desk.jpg)

</details>

### 6.4 Text and Image Together

The multimodal workflow accepts both modalities.

The system processes the textual and visual inputs through their respective components and uses the implemented multimodal processing workflow.

### 6.5 Input-to-Output Workflow

The general processing sequence is:

1. User submits text, an image, or both.
2. The application validates and prepares the input.
3. The relevant preprocessing component transforms the input.
4. The selected model processes the prepared information.
5. The classification workflow generates its output.
6. The application displays the result and available heuristic explanation.

**Note:** Demonstration outputs should be interpreted as outputs from the particular synthetic test inputs used during local verification, not as clinical assessments or general performance guarantees.

---

## 7. System Architecture

XAI-SM-MHMS uses a modular architecture that separates the web application, preprocessing components, model implementations, and explainability functionality.

### 7.1 Main Components

| Component | Responsibility |
|---|---|
| Flask application | Handles user requests, routes, and application logic |
| Web interface | Provides text, image, and multimodal input screens |
| Text preprocessing | Prepares text for model inference |
| Text classifier | Extracts and classifies textual representations |
| Image classifier | Processes visual input |
| Fusion component | Supports multimodal feature processing |
| Classification workflow | Organizes the prediction stages |
| Heuristic explainer | Generates the implemented keyword-based explanations |
| Results interface | Displays predictions and available explanations |

### 7.2 Architecture Diagram

```mermaid
flowchart TD
    A[User] --> B[Flask Web Application]

    B --> C{Input Type}

    C --> D[Text Input]
    C --> E[Image Input]
    C --> F[Text + Image]

    D --> G[Text Preprocessing]
    E --> H[Image Preprocessing]

    G --> I[Text Classification Model]
    H --> J[Visual Classification Model]

    F --> G
    F --> H

    I --> K[Multimodal Processing / Fusion]
    J --> K

    K --> L[Classification Workflow]

    I --> L
    J --> L

    L --> M[Prediction Results]
    M --> N[Heuristic Explainability]
    N --> O[Web Results Interface]
```

The diagram represents the system's conceptual input and processing structure. Individual execution paths depend on the selected analysis mode.

---

## 8. Classification Workflow

The application follows a two-stage classification workflow.

### Stage 1: Binary Classification

The initial stage separates the submitted content into two broad categories:

- Normal
- Disorder

This stage provides the initial classification result.

### Stage 2: Detailed Classification Workflow

Following the initial classification, the application provides the subsequent detailed result workflow (`Anxiety` vs. `Other (Depression / Stress / Suicidal)`).

The detailed output must be interpreted according to the actual model output and supported classification configuration. A binary disorder prediction must not be interpreted as identifying a single individual disorder inside the grouped `Other` category.

### Classification Diagram

```mermaid
flowchart TD
    A[Submitted Content] --> B[Input Processing]
    B --> C[Relevant Model Inference]
    C --> D[Stage 1: Binary Classification]

    D --> E{Classification Result}

    E -->|Normal| F[Normal Result]
    E -->|Disorder| G[Stage 2: Detailed Result Workflow]

    F --> H[Result Presentation]
    G --> H

    H --> I[Heuristic Explanation, Where Available]
```

The system's output is intended for research and educational demonstration, not clinical decision-making.

---

## 9. Models and Technologies

The project uses transformer-based NLP, deep learning-based computer vision, and multimodal processing.

### 9.1 Core Model Components

| Component | Technology | Role |
|---|---|---|
| Text classifier | BERT-based architecture | Text representation and classification |
| Visual classifier | ResNet-based architecture | Image feature extraction and classification |
| Fusion component | Mixture-of-Experts architecture | Multimodal feature processing |
| Web backend | Flask | Application routing and inference interface |
| Text processing | Python NLP utilities | Text preparation |
| Explainability | Heuristic keyword-based implementation | Human-readable supporting explanations |

The clean repository separates the model implementations into modular files:

- `src/models/bert_classifier.py`
- `src/models/resnet_classifier.py`
- `src/models/fusion_moe.py`

These files represent the extracted model components included in the clean repository. Their inclusion does not mean every experimental model from the original research environment is part of the deployed application.

### 9.2 Development Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning and model inference |
| Transformers | Transformer-based NLP components |
| Flask | Web application backend |
| HTML | Web page structure |
| CSS | Interface styling |
| JavaScript | Client-side interactions |
| NumPy | Numerical processing |
| Pandas | Tabular data processing |
| Pytest | Automated testing |
| Playwright | Browser automation and interface testing |
| Ruff | Python linting |

---

## 10. Explainable AI

Explainability is an important part of XAI-SM-MHMS.

Deep learning models can generate predictions without naturally providing explanations that are easy for users to interpret.

The project therefore includes a heuristic explanation component.

**Implementation:** `src/explainability/heuristic_explainer.py`

### 10.1 Runtime Heuristic Explainability

The implemented explanation component provides keyword-based supporting information associated with the submitted text and displayed classification result.

Its purpose is to make selected aspects of the output easier to inspect.

However, keyword-based explanations do not establish the actual internal reasoning of a neural network.

### 10.2 Research Explainability

Additional explainability techniques, including Integrated Gradients, Grad-CAM++, and SHAP, are discussed in the project's documentation as research concepts.

They must not be interpreted as active runtime features unless separately implemented and verified.

### 10.3 Explainability Limitations

- A keyword explanation is not a clinical interpretation.
- Highlighted words do not prove causation.
- Heuristic explanations may miss context, sarcasm, and nuanced expressions.
- An explanation should not be treated as proof that a prediction is correct.

---

## 11. Evaluation Results

The project includes experimental evaluations of different model configurations and classification settings.

The following figures are reported separately because they belong to different evaluation configurations.

### 11.1 Reported F1 Results

| Experiment | Classification Setting | Reported F1 |
|---|---|---:|
| Mixture-of-Experts Fusion | Binary Equal | 96.25% |
| Cross-Modal Attention | Binary IHT | 95.61% |
| Mixture-of-Experts Fusion | Disorder-Only | 94.04% |
| Cross-Modal Attention | 3-Class | 92.42% |

### 11.2 Evaluation Visualization

![Evaluation Summary](assets/readme/diagrams/evaluation-summary.png)

### 11.3 Interpreting the Results

These results represent separate experimental configurations.

They should not be combined into one overall system score because:

- The classification tasks differ.
- The evaluation settings differ.
- The reported results may use different data distributions.
- Model comparisons must be made within comparable experimental conditions.

The experimental figures do not automatically represent the performance of every model or inference path in the deployed Flask application.

For detailed methodology and evaluation qualifications, see [`docs/EVALUATION_SUMMARY.md`](docs/EVALUATION_SUMMARY.md).

---

## 12. Project Structure

The clean repository is organized to make the application easier to understand, maintain, and extend.

```text
XAI-SM-MHMS/
│
├── assets/
│   └── readme/
│       ├── screenshots/
│       ├── images/
│       ├── diagrams/
│       └── examples/
│
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── PROBLEM_STATEMENT.md
│   ├── SYSTEM_ARCHITECTURE.md
│   ├── METHODOLOGY.md
│   ├── CLASSIFICATION_WORKFLOW.md
│   ├── MODEL_OVERVIEW.md
│   ├── DATASET_OVERVIEW.md
│   ├── PREPROCESSING_WORKFLOW.md
│   ├── EXPLAINABILITY.md
│   ├── EVALUATION_SUMMARY.md
│   ├── LIMITATIONS.md
│   ├── FUTURE_WORK.md
│   └── MODEL_WEIGHTS_GUIDE.md
│
├── models/
│   └── checkpoints/
│       ├── .gitkeep
│       └── README.md
│
├── src/
│   ├── app/
│   │   ├── static/css/style.css
│   │   ├── templates/
│   │   ├── tmp_uploads/.gitkeep
│   │   ├── app.py
│   │   ├── requirements-app.txt
│   │   ├── run.bat
│   │   └── README.md
│   │
│   ├── models/
│   │   ├── bert_classifier.py
│   │   ├── resnet_classifier.py
│   │   ├── fusion_moe.py
│   │   └── __init__.py
│   │
│   ├── explainability/
│   │   ├── heuristic_explainer.py
│   │   └── __init__.py
│   │
│   └── preprocessing/
│       ├── text_pipeline.py
│       └── __init__.py
│
├── tests/
│   ├── fixtures/
│   │   └── synthetic_data.py
│   ├── integration/
│   │   └── test_checkpoint_compatibility.py
│   ├── test_preprocessing.py
│   ├── test_model_architectures.py
│   ├── test_gui_playwright.py
│   └── __init__.py
│
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-preprocessing.txt
├── requirements-dev.txt
└── README.md
```

---

## 13. Installation and Setup

### 13.1 Requirements

- Windows 10 or Windows 11.
- Python 3.10.
- Git (for cloning the repository).
- Sufficient memory and disk space for the required dependencies and separately obtained model weights.

GPU availability depends on the installed PyTorch build and compatible hardware. A compatible CPU configuration may also be used where supported by the model dependencies.

### 13.2 Clone the Repository

```bash
git clone YOUR_PRIVATE_REPOSITORY_URL
cd YOUR_REPOSITORY_DIRECTORY
```

Replace the placeholders with your actual private repository URL and directory name.

### 13.3 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### 13.4 Install Dependencies

For the application (installs `-r src/app/requirements-app.txt`):

```bash
python -m pip install -r requirements.txt
```

For preprocessing functionality:

```bash
python -m pip install -r requirements-preprocessing.txt
```

For development and testing:

```bash
python -m pip install -r requirements-dev.txt
```

Use the dependency files according to the functionality you need. Avoid installing unnecessary development dependencies on an application-only machine.

### 13.5 Configure Environment Variables

Create your local `.env` file using `.env.example` as a reference.

Set the required configuration values, including a secure Flask secret key and the appropriate model directory.

Never commit `.env` or any real API credentials.

### 13.6 Configure Model Weights

Obtain the required model weights separately through authorized access.

Follow:

[`docs/MODEL_WEIGHTS_GUIDE.md`](docs/MODEL_WEIGHTS_GUIDE.md)

The repository does not include trained checkpoints.

### 13.7 Run the Application

Use the provided Windows launcher from the repository root:

```bash
src\app\run.bat
```

Or run the Flask application module directly from the repository root:

```bash
python -m src.app.app
```

Open `http://127.0.0.1:5000` in your browser.

---

## 14. Model Weights

For security, storage, and repository-size reasons, trained model checkpoints are not included in this public-facing source structure.

This includes files such as:

- `.pt`
- `.pth`
- `.safetensors`
- Other large binary model artifacts

Users must obtain the required model weights separately through authorized access.

The model-weight documentation explains the expected placement and configuration.

See [`docs/MODEL_WEIGHTS_GUIDE.md`](docs/MODEL_WEIGHTS_GUIDE.md).

---

## 15. Testing and Verification

The clean-copy migration was subjected to application, architecture, preprocessing, security, and compatibility checks.

### 15.1 Verification Summary

| Test | Status | Result |
|---|---|---|
| Fresh virtual environment installation | PASS | Dependencies installed under Python 3.10.0 |
| Preprocessing tests | PASS | Included in automated test run |
| Model architecture tests | PASS | Included in automated test run |
| Mock Flask API tests | PASS | Included in automated test run |
| Checkpoint compatibility | PASS | Six local checkpoints tested (`TEST_CHECKPOINT_DIR` set) |
| Logit parity | PASS | Maximum absolute difference: `0.00e+00` |
| Live browser screenshot capture | PASS | Application tested with headless Chromium |
| Synthetic inference examples | PASS | Local application executed with synthetic inputs |
| Ruff linting | PASS | All selected checks passed |
| Detect-secrets scan | PASS | Empty findings |
| README link and image validation | PASS | 30 local references resolved |
| Default Playwright Chromium run | FAIL | Required browser build was unavailable |
| Uncached clean-machine installation | NOT VERIFIED | Existing package and Hugging Face caches were available |

### 15.2 Automated Tests

With `TEST_CHECKPOINT_DIR` pointing to local checkpoints, the non-browser suite command is:

```bash
pytest -v -k "not browser"
```

Observed result with local checkpoints supplied:

```text
8 passed
```

*(Without local checkpoints present, `test_checkpoint_compatibility.py` is skipped cleanly, yielding `7 passed, 1 skipped`.)*

### 15.3 Checkpoint Compatibility

The extracted model implementations were tested against all six available local checkpoints.

Reported results:

- Missing keys: 0
- Unexpected keys: 0
- Logit parity: True
- Maximum absolute difference: `0.00e+00`

### 15.4 Browser Testing Qualification

Live browser testing succeeded using the available cached Chromium executable.

The default Playwright browser command failed because its requested browser build was not installed.

Therefore, the browser testing environment still requires a reproducible setup (`playwright install chromium`) on a fresh machine.

---

## 16. Data Privacy and Security

The repository is structured to keep sensitive research and training resources separate from the source-code distribution.

The clean copy excludes:

- Original training datasets.
- Raw personal or social media records.
- Large model checkpoints.
- API credentials and environment secrets.
- Private research scripts.
- Confidential research reports.
- Training and data-generation scripts.
- Intermediate experiment files.
- Unrelated projects and archived material.

The repository also includes:

- `.gitignore`
- `.env.example`
- Dependency separation.
- Secret scanning.
- Binary-file checks.
- Model-weight handling documentation.

Users should independently review the contents of the repository before publishing it.

---

## 17. Limitations

XAI-SM-MHMS is an academic AI system and has important limitations.

1. **Not a diagnostic system:** Predictions do not establish the presence of a mental-health condition.
2. **Context limitations:** Text and image interpretation may miss cultural, linguistic, and situational context.
3. **Heuristic explainability:** Keyword-based explanations are limited and cannot establish neural-network reasoning.
4. **Dataset limitations:** Model performance depends on the quality, distribution, and representativeness of the training and evaluation data.
5. **Generalization:** Experimental performance does not guarantee equivalent performance on unseen real-world social media content.
6. **Model availability:** Trained checkpoints are distributed separately.
7. **Experimental versus deployed models:** Not every research experiment is integrated into the live application.

---

## 18. Future Improvements

Potential directions for further development include:

- More robust multilingual text processing.
- Improved multimodal representation learning.
- Further validation of classification performance.
- More advanced explainability methods.
- Better handling of context, sarcasm, and ambiguous expressions.
- Improved model calibration.
- More extensive testing across unseen datasets.
- Enhanced user-interface accessibility.
- Reproducible deployment and model-weight management.

---

## 19. Documentation

Detailed technical documentation is available in the `docs/` directory.

| Document | Description |
|---|---|
| [Project Overview](docs/PROJECT_OVERVIEW.md) | Complete introduction to the project |
| [Problem Statement](docs/PROBLEM_STATEMENT.md) | Research problem and motivation |
| [System Architecture](docs/SYSTEM_ARCHITECTURE.md) | System components and architecture |
| [Methodology](docs/METHODOLOGY.md) | Project methodology |
| [Classification Workflow](docs/CLASSIFICATION_WORKFLOW.md) | Two-stage classification process |
| [Model Overview](docs/MODEL_OVERVIEW.md) | Model architecture and components |
| [Dataset Overview](docs/DATASET_OVERVIEW.md) | Dataset structure and background |
| [Preprocessing Workflow](docs/PREPROCESSING_WORKFLOW.md) | Data preprocessing |
| [Explainability](docs/EXPLAINABILITY.md) | Explainability implementation and concepts |
| [Evaluation Summary](docs/EVALUATION_SUMMARY.md) | Experimental evaluation results |
| [Limitations](docs/LIMITATIONS.md) | Known system limitations |
| [Future Work](docs/FUTURE_WORK.md) | Potential improvements |
| [Model Weights Guide](docs/MODEL_WEIGHTS_GUIDE.md) | Model-weight configuration |

---

## 20. Disclaimer

XAI-SM-MHMS is an academic and research-oriented artificial intelligence project.

It is designed to demonstrate multimodal content analysis and explainable machine-learning techniques. It is **not a medical device, clinical diagnostic tool, or replacement for professional mental-health assessment**.

The system's outputs should not be used as the sole basis for medical, psychological, employment, educational, or other consequential decisions.

A model prediction does not establish that an individual has a mental-health condition or is at risk of self-harm.

## 21. Acknowledgements

This project represents academic work involving multimodal artificial intelligence, deep learning, natural language processing, computer vision, and explainable AI.

Team members, supervisors, and institutional acknowledgements should be added here only after the relevant individuals have approved public attribution.

---

**XAI Social Media Mental Health Monitoring System (XAI-SM-MHMS)**

*Explainable AI. Multimodal Analysis. Responsible Mental Health Monitoring.*
