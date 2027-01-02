# Bite & Brew Chatbot — Member 3 (TP2633)

This package contains Member 3's NLP retrieval model and Streamlit chatbot interface for the **Bite & Brew** group project.

## Contents
- `app.py` — Streamlit chatbot application (preprocessing, TF-IDF vectorisation, cosine similarity ranking, threshold fallback, debug inspector).
- `test_retriever.py` — Lightweight CLI smoke test for verifying retrieval and fallback behaviour.
- `bite_and_brew_dataset.csv` — CSV export of 100 Q&A dataset (`question`, `intent`, `answer`).
- `bite_and_brew_task2_dataset.xlsx` — Original Excel dataset kept as a fallback source.
- `requirements.txt` — Python dependencies.

## Setup & Run 
```bash
#Run the command below in project folder
cd /d "path"

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python test_retriever.py
streamlit run app.py
```
