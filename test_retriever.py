import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re


def preprocess_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s.]", " ", text.lower().strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def main() -> None:
    df = pd.read_csv("bite_and_brew_dataset.csv")
    processed = df["question"].apply(preprocess_text)
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True)
    mat = vec.fit_transform(processed)

    queries = [
        ("What time do you open?", True),
        ("How much is nasi lemak?", True),
        ("Do you have vegetarian food?", True),
        ("Can I book a table?", True),
        ("What is the weather in Tokyo?", False),
    ]
    threshold = 0.25
    for q, expected_match in queries:
        q_vec = vec.transform([preprocess_text(q)])
        scores = cosine_similarity(q_vec, mat).flatten()
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])
        matched = best_score >= threshold
        intent = df.loc[best_idx, "intent"] if matched else "fallback"
        print(f"Q={q!r} -> matched={matched} (expected={expected_match}) intent={intent} score={best_score:.3f}")


if __name__ == "__main__":
    main()
