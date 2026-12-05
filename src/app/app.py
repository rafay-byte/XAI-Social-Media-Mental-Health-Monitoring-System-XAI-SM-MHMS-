import os
import sys
import uuid
import traceback

from dotenv import load_dotenv
import torch
import torchvision.transforms as transforms
from transformers import BertTokenizer
from flask import Flask, render_template, request, jsonify, session
from PIL import Image

# Ensure repository root is importable regardless of current working directory
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.bert_classifier import BertClassifier  # noqa: E402
from src.models.resnet_classifier import ResNetClassifier  # noqa: E402
from src.models.fusion_moe import MultimodalClassifier  # noqa: E402
from src.explainability.heuristic_explainer import build_xai  # noqa: E402

load_dotenv(os.path.join(REPO_ROOT, ".env"))

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SECURITY & ENVIRONMENT CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
FLASK_ENV = (os.getenv("FLASK_ENV") or "development").strip().lower()
_secret_key = (os.getenv("FLASK_SECRET_KEY") or "").strip()

if FLASK_ENV == "production":
    if not _secret_key:
        raise RuntimeError(
            "CRITICAL SECURITY ERROR: FLASK_SECRET_KEY environment variable "
            "must be set when FLASK_ENV=production."
        )
    app.secret_key = _secret_key
else:
    app.secret_key = _secret_key or os.urandom(32).hex()

TESTING_MOCK = (os.getenv("ESMS_TESTING_MOCK") or "").strip().lower() in (
    "1",
    "true",
    "yes",
)

UPLOAD_TMP = os.path.join(os.path.dirname(__file__), "tmp_uploads")
os.makedirs(UPLOAD_TMP, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT PATH RESOLUTION (Immune to CWD; supports blank/missing env)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CHECKPOINT_DIR = os.path.join(REPO_ROOT, "models", "checkpoints")
_env_model_dir = (os.getenv("MODEL_DIR") or "").strip()
BASE_DIR = os.path.abspath(
    _env_model_dir if _env_model_dir else DEFAULT_CHECKPOINT_DIR
)

MODEL_PATHS = {
    "resnet_binary": os.path.join(BASE_DIR, "RESNET_BINARY.pth"),
    "resnet_2class": os.path.join(
        BASE_DIR, "RESNET_2CLASS_FURTHER_IF_DISORDER.pth"
    ),
    "bert_binary": os.path.join(BASE_DIR, "MB_BINARY.pt"),
    "bert_2class": os.path.join(BASE_DIR, "MB_2CLASS_FURTHER_IF_DISORDER.pt"),
    "multimodal_binary": os.path.join(BASE_DIR, "MULTIMODAL_MB+RN.pth"),
    "multimodal_2class": os.path.join(BASE_DIR, "MULTIMODAL_MB+RN_2CLASS.pth"),
}

BERT_MODEL_NAME = "bert-base-uncased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 512

# ─────────────────────────────────────────────────────────────────────────────
# MODEL CACHE — load once, reuse across requests
# ─────────────────────────────────────────────────────────────────────────────
_cache = {}


def _strip_prefix(sd, prefix):
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in sd.items()
    }


def _load(key, model_obj):
    if key in _cache:
        return _cache[key]
    path = MODEL_PATHS[key]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {path}. "
            "Place the required checkpoints inside models/checkpoints/ or set MODEL_DIR. "
            "See docs/MODEL_WEIGHTS_GUIDE.md for instructions."
        )

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    sd = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt

    truly_missing = []
    for attempt_sd in [
        sd,
        _strip_prefix(sd, "module."),
        _strip_prefix(sd, "model."),
    ]:
        missing, _unexpected = model_obj.load_state_dict(
            attempt_sd, strict=False
        )
        truly_missing = [k for k in missing if "num_batches_tracked" not in k]
        if len(truly_missing) == 0:
            break

    if truly_missing:
        print(
            f"[WARN] {key}: {len(truly_missing)} missing keys: {truly_missing[:5]}"
        )

    model_obj.to(DEVICE).eval()
    _cache[key] = model_obj
    return model_obj


def get_resnet(key):
    return _load(key, ResNetClassifier(num_classes=2))


def get_bert(key):
    return _load(key, BertClassifier(num_classes=2))


def get_multimodal(key):
    return _load(key, MultimodalClassifier(num_classes=2))


# ─────────────────────────────────────────────────────────────────────────────
# TOKENIZER
# ─────────────────────────────────────────────────────────────────────────────
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        bert_vocab = os.path.join(
            os.path.dirname(MODEL_PATHS["bert_binary"]), "vocab.txt"
        )
        if os.path.exists(bert_vocab):
            _tokenizer = BertTokenizer(vocab_file=bert_vocab)
        else:
            _tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
    return _tokenizer


def tokenize(text):
    tok = get_tokenizer()
    enc = tok(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
_img_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ]
)


def load_image(path):
    if not path or not os.path.exists(path):
        raise ValueError(f"Invalid image path: {path!r}")
    img = Image.open(path).convert("RGB")
    return _img_transform(img).unsqueeze(0).to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _predict(logits):
    """logits [1, C] -> (class_idx, confidence_float)."""
    probs = torch.softmax(logits, dim=1).squeeze()
    idx = int(torch.argmax(probs).item())
    conf = round(float(probs[idx].item()), 4)
    return idx, conf


def _derive_mode(text, image_path):
    has_text = bool(text)
    has_image = bool(image_path) and os.path.exists(image_path)
    if has_text and has_image:
        return "multimodal"
    if has_image:
        return "image"
    return "text"


def _mock_binary_classify(text, image_path):
    """Deterministic mock inference used ONLY when ESMS_TESTING_MOCK=true."""
    mode = _derive_mode(text, image_path)
    low = (text or "").lower()
    is_disorder = any(
        k in low
        for k in (
            "anxious",
            "panic",
            "hopeless",
            "sad",
            "depressed",
            "stressed",
            "overwhelmed",
        )
    )
    if is_disorder or (mode == "image" and not text):
        return (1, 0.9125), mode
    return (0, 0.9410), mode


def binary_classify(text, image_path):
    """Stage 1: Binary classification (0 = Normal, 1 = Mental Disorder Detected)."""
    if TESTING_MOCK:
        return _mock_binary_classify(text, image_path)

    mode = _derive_mode(text, image_path)
    with torch.no_grad():
        if mode == "multimodal":
            img = load_image(image_path)
            ids, mask = tokenize(text)
            logits = get_multimodal("multimodal_binary")(ids, mask, img)
        elif mode == "image":
            logits = get_resnet("resnet_binary")(load_image(image_path))
        else:
            ids, mask = tokenize(text)
            logits = get_bert("bert_binary")(ids, mask)
    return _predict(logits), mode


DISORDER_LABELS = {
    0: "Anxiety",
    1: "Other (Depression / Stress / Suicidal)",
}


def disorder_classify(text, image_path, mode):
    """Stage 2: Disorder sub-classification (0 = Anxiety, 1 = Other)."""
    if TESTING_MOCK:
        low = (text or "").lower()
        idx = 0 if ("anxious" in low or "panic" in low) else 1
        return DISORDER_LABELS[idx], 0.8850

    with torch.no_grad():
        if mode == "multimodal":
            img = load_image(image_path)
            ids, mask = tokenize(text)
            logits = get_multimodal("multimodal_2class")(ids, mask, img)
        elif mode == "image":
            logits = get_resnet("resnet_2class")(load_image(image_path))
        else:
            ids, mask = tokenize(text)
            logits = get_bert("bert_2class")(ids, mask)

    idx, conf = _predict(logits)
    return DISORDER_LABELS[idx], conf


# ─────────────────────────────────────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/select")
def select():
    return render_template("select.html")


@app.route("/multimodal")
def multimodal():
    return render_template("multimodal.html")


@app.route("/unimodal")
def unimodal():
    return render_template("unimodal.html")


@app.route("/api/classify", methods=["POST"])
def classify():
    try:
        text = request.form.get("text", "").strip()
        image_path = None

        if "image" in request.files and request.files["image"].filename:
            f = request.files["image"]
            ext = os.path.splitext(f.filename)[1] or ".jpg"
            fname = uuid.uuid4().hex + ext
            image_path = os.path.join(UPLOAD_TMP, fname)
            f.save(image_path)

        if not text and not image_path:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Please provide text, an image, or both.",
                    }
                ),
                400,
            )

        (label, conf), mode = binary_classify(text, image_path)

        session["last_text"] = text
        session["last_image"] = image_path
        session["last_mode"] = mode
        session["binary_label"] = label
        session["binary_conf"] = conf

        return jsonify(
            {
                "status": "ok",
                "label": label,
                "label_name": (
                    "Normal" if label == 0 else "Mental Disorder Detected"
                ),
                "confidence": conf,
                "mode": mode,
            }
        )

    except Exception as e:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": str(e),
                    "trace": traceback.format_exc(),
                }
            ),
            500,
        )


@app.route("/result")
def result():
    return render_template(
        "result.html",
        label=session.get("binary_label", 0),
        conf=session.get("binary_conf", 0.0),
        mode=session.get("last_mode", "multimodal"),
    )


@app.route("/api/further_classify", methods=["POST"])
def further_classify():
    try:
        if session.get("binary_label", 0) != 1:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Further classification is only available when a disorder was detected.",
                    }
                ),
                400,
            )

        text = session.get("last_text", "")
        image_path = session.get("last_image", None)
        mode = session.get("last_mode", "multimodal")

        disorder, conf = disorder_classify(text, image_path, mode)
        has_image = bool(image_path) and os.path.exists(image_path)
        xai = build_xai(text, disorder, has_image=has_image)

        session["disorder"] = disorder
        session["dis_conf"] = conf
        session["xai"] = xai

        return jsonify(
            {
                "status": "ok",
                "disorder": disorder,
                "confidence": conf,
                "xai": xai,
            }
        )

    except Exception as e:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": str(e),
                    "trace": traceback.format_exc(),
                }
            ),
            500,
        )


@app.route("/detailed")
def detailed():
    dis_conf = session.get("dis_conf", 0.0)
    return render_template(
        "detailed.html",
        disorder=session.get("disorder", "Unknown"),
        dis_conf=dis_conf,
        xai=session.get("xai", {}),
        mode=session.get("last_mode", "multimodal"),
    )


@app.route("/api/xai_keywords")
def xai_keywords():
    """Return keyword importance from the last session XAI data."""
    xai = session.get("xai", None)
    if not xai:
        text = session.get("last_text", "")
        if not text:
            return jsonify({"top_words": []})
        image_path = session.get("last_image", None)
        has_image = bool(image_path) and os.path.exists(image_path)
        xai = build_xai(text, "Binary screening", has_image=has_image)
        session["xai"] = xai
    return jsonify({"top_words": xai.get("top_words", [])})


if __name__ == "__main__":
    debug_mode = FLASK_ENV != "production"
    app.run(debug=debug_mode, port=5000)
