MENTAL_KEYWORDS = {
    "sad", "lonely", "hopeless", "tired", "anxious", "fear", "worry", "crying",
    "depressed", "stressed", "hurt", "pain", "alone", "empty", "worthless", "dark",
    "numb", "helpless", "suicidal", "die", "dead", "panic", "restless", "nervous",
    "overwhelmed", "guilt", "ashamed", "exhausted", "broken", "trapped", "useless",
}


def build_xai(text, disorder, has_image=True):
    """
    Generate runtime heuristic explainability output for the ESMS web UI.

    Scores up to the first 30 whitespace tokens against MENTAL_KEYWORDS (assigning
    0.95 to keyword hits and deterministic bounded heuristic weights to other words)
    and attaches visual cue importance placeholders when an image was provided.
    """
    words = text.split() if text else []
    scored = [
        (
            w,
            0.95
            if w.lower().strip(".,!?;:\"'") in MENTAL_KEYWORDS
            else round(0.05 + 0.4 * (abs(hash(w)) % 100) / 100, 2),
        )
        for w in words[:30]
    ]
    top_words = sorted(scored, key=lambda x: -x[1])[:10]

    image_features = (
        [
            {"feature": "Facial expression cues", "importance": 0.82},
            {"feature": "Color / brightness tone", "importance": 0.65},
            {"feature": "Contextual scene background", "importance": 0.48},
            {"feature": "Foreground object presence", "importance": 0.31},
        ]
        if has_image
        else []
    )

    return {
        "disorder": disorder,
        "top_words": top_words,
        "image_features": image_features,
        "explanation_text": (
            f"Stage 2 classification indicates <strong>{disorder}</strong>. "
            f"The keyword scores above reflect heuristic runtime lexicon matching"
            f"{' alongside visual cue reference weights' if has_image else ''}."
        ),
    }
