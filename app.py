import os
import re
from typing import Any, Dict, List, Optional


import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


APP_TITLE = "Bite & Brew — NLP Retrieval Chatbot"
DEFAULT_CSV_PATH = "bite_and_brew_dataset.csv"
DEFAULT_XLSX_PATH = "bite_and_brew_task2_dataset.xlsx"
DEFAULT_THRESHOLD = 0.25

FALLBACK_MESSAGE = (
    "Sorry, I could not find a confident match for that question in the Bite & Brew "
    "knowledge base. Try rephrasing your query (e.g., ask about opening hours, menu, "
    "prices, reservations, halal info, vegetarian options, payment methods, or contact details), "
    "or contact us at hello@biteandbrew.example."
)

PRESERVED_WORDS = {
    "no", "not", "nor", "can", "what", "when", "where", "how", "who",
    "is", "are", "do", "does", "at", "in", "on", "for", "with"
}
BASIC_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "from",
    "by", "as", "it", "its", "this", "that", "these", "those", "be",
    "been", "being", "have", "has", "had", "will", "would", "should",
    "could", "may", "might", "i", "me", "my", "we", "our", "you", "your"
}
STOPWORDS = BASIC_STOPWORDS - PRESERVED_WORDS


def preprocess_text(text: str, remove_stopwords: bool = False) -> str:
    """Lowercase, strip punctuation/noise, collapse spaces, and optionally filter stopwords."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s.]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = cleaned.split(" ") if cleaned else []
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    return " ".join(tokens)


def load_dataset(csv_path: str = DEFAULT_CSV_PATH, xlsx_path: str = DEFAULT_XLSX_PATH) -> pd.DataFrame:
    """Load the Bite & Brew Q&A dataset from CSV (preferred) or XLSX fallback."""
    if os.path.exists(csv_path):
        df_local = pd.read_csv(csv_path)
    elif os.path.exists(xlsx_path):
        df_local = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    else:
        raise FileNotFoundError(
            f"Dataset not found. Expected '{csv_path}' or '{xlsx_path}' in the project directory."
        )

    df_local.columns = [c.strip().lower() for c in df_local.columns]
    required = {"question", "intent", "answer"}
    if not required.issubset(set(df_local.columns)):
        raise ValueError(f"Dataset must contain columns {required}, found {list(df_local.columns)}")

    df_local = df_local.dropna(subset=["question", "intent", "answer"]).copy()
    df_local["question"] = df_local["question"].astype(str).str.strip()
    df_local["intent"] = df_local["intent"].astype(str).str.strip()
    df_local["answer"] = df_local["answer"].astype(str).str.strip()
    df_local["processed_question"] = df_local["question"].apply(
        lambda q: preprocess_text(q, remove_stopwords=False)
    )
    return df_local.reset_index(drop=True)


@st.cache_resource
def build_retriever(
    csv_path: str = DEFAULT_CSV_PATH,
    xlsx_path: str = DEFAULT_XLSX_PATH,
    ngram_max: int = 2,
    remove_stopwords: bool = False,
) -> Dict[str, Any]:
    """Fit a TF-IDF vectorizer on preprocessed dataset questions."""
    df_local = load_dataset(csv_path=csv_path, xlsx_path=xlsx_path)
    df_local["processed_question"] = df_local["question"].apply(
        lambda q: preprocess_text(q, remove_stopwords=remove_stopwords)
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, ngram_max),
        lowercase=False,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(df_local["processed_question"])
    return {
        "df": df_local,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "remove_stopwords": remove_stopwords,
    }


def retrieve_response(
    query: str,
    retriever: Dict[str, Any],
    threshold: float = DEFAULT_THRESHOLD,
    intent_filter: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Compute cosine similarity between user query and dataset questions."""
    df_local: pd.DataFrame = retriever["df"]
    vectorizer: TfidfVectorizer = retriever["vectorizer"]
    tfidf_matrix = retriever["tfidf_matrix"]
    remove_stopwords: bool = retriever["remove_stopwords"]

    cleaned_query = preprocess_text(query, remove_stopwords=remove_stopwords)
    if not cleaned_query:
        return {
            "matched": False,
            "answer": FALLBACK_MESSAGE,
            "intent": "fallback",
            "score": 0.0,
            "matched_question": None,
            "cleaned_query": cleaned_query,
            "top_matches": [],
        }

    query_vec = vectorizer.transform([cleaned_query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    candidate_indices = list(range(len(df_local)))
    if intent_filter and intent_filter != "All Intents":
        candidate_indices = [i for i in candidate_indices if df_local.loc[i, "intent"] == intent_filter]
        if not candidate_indices:
            candidate_indices = list(range(len(df_local)))

    ranked = sorted(candidate_indices, key=lambda i: scores[i], reverse=True)
    top_matches: List[Dict[str, Any]] = []
    for idx in ranked[:top_k]:
        top_matches.append({
            "index": int(idx),
            "intent": str(df_local.loc[idx, "intent"]),
            "question": str(df_local.loc[idx, "question"]),
            "answer": str(df_local.loc[idx, "answer"]),
            "score": float(scores[idx]),
        })

    best = top_matches[0]
    best_score = best["score"]

    if best_score < threshold:
        return {
            "matched": False,
            "answer": FALLBACK_MESSAGE,
            "intent": "fallback",
            "score": best_score,
            "matched_question": best["question"],
            "cleaned_query": cleaned_query,
            "top_matches": top_matches,
        }

    return {
        "matched": True,
        "answer": best["answer"],
        "intent": best["intent"],
        "score": best_score,
        "matched_question": best["question"],
        "cleaned_query": cleaned_query,
        "top_matches": top_matches,
    }


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🍽️", layout="wide")

    st.title("🍽️ Bite & Brew — Restaurant Information Chatbot")
    st.caption(
        "TP2633 Natural Language Computing • Retrieval-based NLP (TF-IDF + Cosine Similarity) • "
        "Simulated restaurant in Bangi, Selangor"
    )

    with st.sidebar:
        st.header("Settings & Diagnostics")
        threshold = st.slider(
            "Cosine Similarity Threshold",
            min_value=0.05,
            max_value=0.80,
            value=DEFAULT_THRESHOLD,
            step=0.05,
            help="Queries below this score trigger the fallback response.",
        )
        ngram_max = st.selectbox("TF-IDF N-gram Range", options=[1, 2, 3], index=1)
        remove_stopwords = st.checkbox("Selective Stopword Removal", value=False)
        show_debug = st.checkbox("Show Retrieval Debug Info", value=True)

        retriever = build_retriever(ngram_max=ngram_max, remove_stopwords=remove_stopwords)
        df_local = retriever["df"]

        intents = ["All Intents"] + sorted(df_local["intent"].unique().tolist())
        intent_filter = st.selectbox("Optional Intent Filter", options=intents, index=0)

        st.divider()
        st.markdown("**Dataset Summary**")
        st.write(f"- Total Q&A rows: **{len(df_local)}**")
        st.write(f"- Intents: **{df_local['intent'].nunique()}**")

        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! Welcome to **Bite & Brew**. Ask me about our opening hours, "
                    "location, menu, prices, recommendations, vegetarian options, halal info, "
                    "reservations, payment methods, or contact details."
                ),
                "meta": None,
            }
        ]

    sample_prompts = [
        "What time do you open?",
        "Where is Bite & Brew located?",
        "How much is nasi lemak?",
        "Do you have vegetarian food?",
        "Can I book a table for 4 people?",
        "What is the weather in Tokyo?",
    ]
    st.markdown("**Quick Test Prompts:**")
    cols = st.columns(3)
    clicked_prompt = None
    for idx, prompt in enumerate(sample_prompts):
        if cols[idx % 3].button(prompt, key=f"sample_{idx}", use_container_width=True):
            clicked_prompt = prompt

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if show_debug and msg.get("meta"):
                meta = msg["meta"]
                st.caption(
                    f"Intent: `{meta['intent']}` | Score: `{meta['score']:.3f}` | "
                    f"Matched Q: *{meta['matched_question']}*"
                )

    user_input = st.chat_input("Ask a question about Bite & Brew...")
    query = user_input or clicked_prompt

    if query:
        st.session_state.messages.append({"role": "user", "content": query, "meta": None})
        with st.chat_message("user"):
            st.markdown(query)

        result = retrieve_response(
            query=query,
            retriever=retriever,
            threshold=threshold,
            intent_filter=intent_filter,
            top_k=3,
        )

        reply = result["answer"]
        if not result["matched"]:
            reply = f"⚠️ {reply}"

        st.session_state.messages.append({"role": "assistant", "content": reply, "meta": result})
        with st.chat_message("assistant"):
            st.markdown(reply)
            if show_debug:
                st.caption(
                    f"Intent: `{result['intent']}` | Score: `{result['score']:.3f}` | "
                    f"Cleaned query: `{result['cleaned_query']}`"
                )
                with st.expander("Top-3 Cosine Similarity Matches"):
                    st.dataframe(pd.DataFrame(result["top_matches"])[["intent", "question", "score"]])


if __name__ == "__main__":
    main()
