from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import requests
import json


# ---------- Read PDF ----------
def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


# ---------- Chunking ----------
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    return splitter.split_text(text)


# ---------- Embedding ----------
model_embed = SentenceTransformer("all-MiniLM-L6-v2")


def build_faiss(chunks):
    embeddings = model_embed.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, embeddings


def search(query, chunks, index, k=3):
    query_emb = model_embed.encode([query])
    _, indices = index.search(query_emb, k)
    return [chunks[i] for i in indices[0]]


# ---------- LLaMA Answer (HTTP + Streaming) ----------
def ask_llama(question, context_chunks):
    # محدود کردن طول context (خیلی مهم)
    context = "\n\n".join(chunk[:800] for chunk in context_chunks)

    prompt = f"""
You are an internal company assistant.
Answer ONLY based on the context below.
If the answer is not in the context, say: "I don't have that information."

Context:
{context}

Question:
{question}
"""

    url = "http://127.0.0.1:11434/api/chat"

    payload = {
        "model": "llama3:8b",
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(url, json=payload, stream=True)

    full_answer = ""

    for line in response.iter_lines():
        if line:
            data = json.loads(line.decode("utf-8"))
            if "message" in data:
                full_answer += data["message"]["content"]

    return full_answer


# ---------- Main ----------
if __name__ == "__main__":
    pdf_path = "../data/hr_policy.pdf"

    print("Loading PDF...")
    text = read_pdf(pdf_path)

    print("Chunking...")
    chunks = chunk_text(text)

    print("Building FAISS...")
    index, _ = build_faiss(chunks)

    question = "What are the company’s official working hours on weekdays?"

    print("\nSearching...")
    relevant_chunks = search(question, chunks, index)

    print("\nAsking LLaMA...\n")
    answer = ask_llama(question, relevant_chunks)

    print("Final Answer:\n")
    print(answer)
