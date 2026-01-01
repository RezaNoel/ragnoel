import pickle
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    return splitter.split_text(text)


model = SentenceTransformer("all-MiniLM-L6-v2")

pdf_path = "../data/hr_policy.pdf"

print("Reading PDF...")
text = read_pdf(pdf_path)

print("Chunking...")
chunks = chunk_text(text)

print("Embedding...")
embeddings = model.encode(chunks)

print("Building FAISS index...")
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))

print("Saving index and chunks...")
faiss.write_index(index, "faiss.index")

with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("DONE. Index ready.")
