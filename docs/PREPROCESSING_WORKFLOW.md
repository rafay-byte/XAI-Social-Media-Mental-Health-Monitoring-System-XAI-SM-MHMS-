# Preprocessing Workflow

ESMS handles preprocessing in two cleanly separated layers:

## 1. Runtime Inference Preprocessing (`src/app/app.py`)
At prediction time in the Flask web application:
- **Text Tokenization (`tokenize`):** Uses `BertTokenizer` (`bert-base-uncased`, or local `vocab.txt` when present in `MODEL_DIR`), `max_length=512`, `padding="max_length"`, `truncation=True`.
- **Image Normalization (`load_image`):** Converts uploaded files to `RGB` via Pillow, resizes to `(224, 224)`, converts to float tensor `[0, 1]`, and applies standard ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

## 2. Reusable Offline NLP Pipeline (`src/preprocessing/text_pipeline.py`)
The standalone NLP normalization pipeline (`preprocess_text`) performs sequential text standardization:
1. HTML tag stripping (`BeautifulSoup`) and entity unescaping (`html.unescape`).
2. URL removal (`http...`, `www...`) and `@username` anonymization (`user_mention`).
3. Unicode emoji demojization (`emoji.demojize`) and common ASCII emoticon mapping (e.g., `:)` -> `smiling_face`, `:(` -> `frowning_face`).
4. Contraction and informal slang expansion (`contractions.fix` + custom slang dictionary).
5. Number tokenization (`num_token`), elongated character clamping (e.g., `soooo` -> `soo`), punctuation normalization (preserving underscores and word boundaries).
6. Stopword filtering with **explicit preservation of negation tokens** (`not`, `no`, `never`, `don't`, `isn't`, etc.) because negations reverse psychological sentiment.
7. Part-of-Speech tagged lemmatization via NLTK (`WordNetLemmatizer`).
