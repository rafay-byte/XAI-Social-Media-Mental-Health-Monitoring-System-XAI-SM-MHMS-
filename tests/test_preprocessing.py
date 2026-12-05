from nltk.stem import WordNetLemmatizer
import nltk

from src.preprocessing.text_pipeline import preprocess_text


def _ensure_minimal_nltk():
    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        try:
            nltk.data.find(pkg)
        except LookupError:
            nltk.download(pkg, quiet=True)


def test_preprocess_preserves_negations_and_strips_urls():
    _ensure_minimal_nltk()
    lemmatizer = WordNetLemmatizer()
    custom_stops = {"the", "a", "is", "to", "i", "am", "on"}
    raw = "I'm NOT feeling well @john_doe check https://example.com #stress :("
    cleaned = preprocess_text(raw, lemmatizer, custom_stops)

    assert "http" not in cleaned
    assert "john_doe" not in cleaned
    assert "user_mention" in cleaned
    assert "not" in cleaned.split()
    assert "frowning_face" in cleaned


def test_preprocess_handles_non_string():
    lemmatizer = WordNetLemmatizer()
    assert preprocess_text(None, lemmatizer, set()) == ""
    assert preprocess_text(12345, lemmatizer, set()) == ""
