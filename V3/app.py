import pickle
import faiss
import json
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer


# ---------- App Config ----------
st.set_page_config(
    page_title="Internal Company AI",
    layout="centered"
)

st.title("🏢 Internal Knowledge Assistant")
st.caption("Local RAG • FAISS • LLaMA • Streaming")


# ---------- Load Heavy Resources ONCE ----------
@st.cache_resource
def load_resources():
    index = faiss.read_index("faiss.index")

    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, chunks, model


index, chunks, model = load_resources()


# ---------- Search ----------
def search(query, k=2):
    query_emb = model.encode([query])
    _, indices = index.search(query_emb, k)
    return [chunks[i][:800] for i in indices[0]]


# ---------- LLaMA Streaming ----------
def ask_llama_stream(question, context_chunks, placeholder):
    context = "\n\n".join(context_chunks)

    prompt = f"""
Answer ONLY using the context below.
If not found, say: I don't know.

Context:
{context}

Question:
{question}
"""

    response = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": "llama3:8b",
            "messages": [{"role": "user", "content": prompt}],
            "options": {
                "num_predict": 120
            }
        },
        stream=True
    )

    full_answer = ""

    for line in response.iter_lines():
        if not line:
            continue

        data = json.loads(line.decode("utf-8"))

        if "message" in data:
            token = data["message"]["content"]
            full_answer += token
            placeholder.markdown(full_answer)

    return full_answer


# ---------- UI ----------
question = st.text_input(
    "❓ Ask a question about company policies:",
    placeholder="e.g. What are the company’s working hours?"
)

ask_button = st.button("Ask")

if ask_button and question:
    context = search(question)

    st.markdown("### 💬 Answer")
    answer_placeholder = st.empty()

    ask_llama_stream(question, context, answer_placeholder)

    with st.expander("🔍 Context used"):
        for i, c in enumerate(context, 1):
            st.markdown(f"**Chunk {i}:**")
            st.write(c)
