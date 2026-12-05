import argparse
import html
import io
import re
import string
import time

import contractions
import emoji
import nltk
import pandas as pd
from bs4 import BeautifulSoup
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def download_nltk_resources():
    """Download NLTK tokenizers, stopwords, POS taggers, and WordNet."""
    resources = [
        "punkt",
        "stopwords",
        "wordnet",
        "omw-1.4",
        "punkt_tab",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
    ]
    for res in resources:
        nltk.download(res, quiet=True)


def get_custom_stop_words():
    """Return English stopwords while preserving critical negation tokens."""
    negations = {
        "no", "not", "nor", "never", "don", "don't", "ain", "aren", "aren't",
        "couldn", "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn",
        "hadn't", "hasn", "hasn't", "haven", "haven't", "isn", "isn't", "ma",
        "mightn", "mightn't", "mustn", "mustn't", "needn", "needn't", "shan",
        "shan't", "shouldn", "shouldn't", "wasn", "wasn't", "weren", "weren't",
        "won", "won't", "wouldn", "wouldn't",
    }
    stop_words = set(stopwords.words("english"))
    return stop_words - negations


def get_wordnet_pos(treebank_tag):
    """Map NLTK Penn Treebank tag to WordNet POS constant."""
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("N"):
        return wordnet.NOUN
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_text(text, lemmatizer, custom_stop_words):
    """Apply full text cleaning, contraction/slang normalization, and POS lemmatization."""
    if not isinstance(text, str):
        return ""

    text = BeautifulSoup(text, "html.parser").get_text()
    text = html.unescape(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "user_mention", text)
    text = emoji.demojize(text, delimiters=("_", "_"))
    text = re.sub(r"^RT\s+", "", text)
    text = text.lower()
    text = contractions.fix(text)

    emoticon_dict = {
        ":)": " smiling_face ",
        ":-)": " smiling_face ",
        ":]": " smiling_face ",
        ":d": " grinning_face ",
        ":-d": " grinning_face ",
        "xd": " grinning_face_with_squinting_eyes ",
        ":p": " face_with_tongue ",
        ":-p": " face_with_tongue ",
        ":(": " frowning_face ",
        ":-(": " frowning_face ",
        ":[": " frowning_face ",
        ":'(": " crying_face ",
        ":-/": " confused_face ",
        ":/": " confused_face ",
        ":|": " neutral_face ",
        ":-|": " neutral_face ",
        ";)": " winking_face ",
        ";-)": " winking_face ",
        "<3": " heart ",
    }
    for emoticon, replacement in emoticon_dict.items():
        safe_emoticon = re.escape(emoticon)
        text = re.sub(safe_emoticon, f" {replacement} ", text)

    slang_dict = {
        "u": " you ",
        "r": " are ",
        "idk": " i do not know ",
        "btw": " by the way ",
        "imho": " in my humble opinion ",
        "afaik": " as far as i know ",
        "omg": " oh my god ",
        "lol": " laughing out loud ",
        "brb": " be right back ",
        "gtg": " got to go ",
        "viceversa": " vice versa ",
        "im": " i am ",
        "ive": " i have ",
        "isnt": " is not ",
        "arent": " are not ",
        "wasnt": " was not ",
        "werent": " were not ",
        "dont": " do not ",
        "doesnt": " does not ",
        "didnt": " did not ",
        "cant": " can not ",
        "wont": " will not ",
        "wouldnt": " would not ",
        "shouldnt": " should not ",
        "hes": " he is ",
        "shes": " she is ",
        "theyre": " they are ",
        "youre": " you are ",
        "weve": " we have ",
        "theyve": " they have ",
    }
    for word, replacement in slang_dict.items():
        text = re.sub(r"\b" + re.escape(word) + r"\b", replacement, text)

    text = text.replace("\n", " ")
    text = text.replace("#", "")
    text = re.sub(r"\d+", " num_token ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = text.replace("-", " ")

    punctuation_to_remove = string.punctuation.replace("_", "").replace("-", "")
    text = text.translate(str.maketrans("", "", punctuation_to_remove))
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in custom_stop_words]
    pos_tags = nltk.pos_tag(tokens)

    lemmatized_tokens = []
    for word, tag in pos_tags:
        wn_tag = get_wordnet_pos(tag)
        lemmatized_tokens.append(lemmatizer.lemmatize(word, pos=wn_tag))

    return " ".join(lemmatized_tokens)


def process_csv(input_csv, output_csv, text_col="statement", label_col="status"):
    """Load an input CSV, compute text metadata features, and save cleaned text."""
    start_time = time.time()
    download_nltk_resources()

    with open(input_csv, "rb") as f:
        raw_data = f.read().decode("utf-8", errors="ignore")

    df = pd.read_csv(io.StringIO(raw_data))
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df[text_col] = df[text_col].fillna("")
    df["unprocessed"] = df[text_col]
    df["text_length"] = df["unprocessed"].str.len()
    df["word_count"] = df["unprocessed"].apply(lambda x: len(x.split()))
    df["all_caps_count"] = df["unprocessed"].apply(
        lambda s: len([w for w in s.split() if w.isupper() and len(w) > 1])
    )
    df["exclamation_count"] = df["unprocessed"].str.count(r"!")
    df["question_mark_count"] = df["unprocessed"].str.count(r"\?")

    lemmatizer = WordNetLemmatizer()
    custom_stop_words = get_custom_stop_words()
    df["processed_text"] = df[text_col].apply(
        lambda x: preprocess_text(x, lemmatizer, custom_stop_words)
    )

    cols = [
        c
        for c in [
            label_col,
            "processed_text",
            "text_length",
            "word_count",
            "all_caps_count",
            "exclamation_count",
            "question_mark_count",
            "unprocessed",
        ]
        if c in df.columns
    ]
    df[cols].to_csv(output_csv, index=False)
    print(f"Saved preprocessed dataset to {output_csv} in {time.time() - start_time:.2f}s")


def main():
    parser = argparse.ArgumentParser(
        description="Run ESMS NLP text preprocessing pipeline on a CSV file."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    parser.add_argument("--text-col", default="statement", help="Input text column name")
    parser.add_argument("--label-col", default="status", help="Target label column name")
    args = parser.parse_args()
    process_csv(args.input, args.output, args.text_col, args.label_col)


if __name__ == "__main__":
    main()
