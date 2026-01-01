# 🧠 RAGNoel – Local RAG System with LLaMA & FAISS

RAGNoel is a **local Retrieval-Augmented Generation (RAG)** system designed for internal company knowledge bases such as HR policies, manuals, and documentation.

This project enables organizations to **search and ask questions over their internal PDF documents** using:
- Semantic search (FAISS)
- Local embeddings (SentenceTransformers)
- Local LLM inference via Ollama (LLaMA 3)
- A fast, real-time UI built with Streamlit

No cloud APIs. No external data sharing.


## 🚀 Features

- 🔍 **Semantic Search** over PDF documents (not keyword-based)
- 🧠 **Local LLM (LLaMA 3)** via Ollama
- ⚡ **Real-time streaming answers** (token-by-token)
- 📄 Supports multi-page PDF documents
- 🧱 FAISS vector index for fast retrieval
- 🖥️ Simple and clean Streamlit interface
- 🔒 Fully offline & privacy-friendly


## 🏗️ Architecture Overview

```

PDF → Text Extraction → Chunking
→ Embeddings (SentenceTransformer)
→ FAISS Index
→ User Query
→ Semantic Search (Top-k Chunks)
→ LLaMA (Ollama)
→ Streamed Answer

```

This is a **classic RAG pipeline**, optimized for local execution and fast user feedback.

## 📁 Project Structure

```

RAGNoel/
│
├── app.py                # Streamlit application (UI + streaming)
├── build_index.py        # One-time script to build FAISS index
├── faiss.index           # Vector index (generated)
├── chunks.pkl            # Text chunks (generated)
├── data/
│   └── hr_policy.pdf     # Example input PDF
│
├── requirements.txt
└── README.md

````

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/RezaNoel/ragnoel.git
cd RAGNoel
````

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 🧠 LLM Setup (Ollama)

Install Ollama and pull a LLaMA model:

```bash
ollama pull llama3:8b
```

> 💡 For faster responses on weaker machines, you can use:

```bash
ollama pull llama3:3b
```

Make sure Ollama is running in the background.


## 📦 Build the Index (One-Time)

Before running the app, build the FAISS index:

```bash
python build_index.py
```

This will generate:

* `faiss.index`
* `chunks.pkl`

You only need to do this **once per document set**.


## ▶️ Run the App

```bash
streamlit run app.py
```

Then open:

```
http://localhost:8501
```

## 🗣️ Example Questions

* “What holidays does the company observe?”
* “How does overtime payment work?”
* “What is the PTO policy?”
* “How many sick leave days are offered?”

The system will answer **only based on the document content**.


## 🌍 Language Support

* ✅ English: fully supported
* ⚠️ Persian (Farsi): supported but embeddings quality depends on the model
* ❌ Images, scanned PDFs, charts, and diagrams are **not supported**

This system is **text-based only**.


## ⚠️ Limitations (By Design)

* No OCR (scanned PDFs are ignored)
* No image / chart understanding
* Table structure may be partially lost during extraction
* Not intended to replace legal or HR professionals

This is an **internal assistant**, not a decision-maker.


## 🧩 Why This Project?

This project demonstrates:

* Practical RAG implementation
* Performance-aware LLM usage
* Real-time UX with streaming
* Privacy-first AI architecture
* Production-ready MVP thinking

Suitable for:

* Internal tools
* Company knowledge assistants
* Proof-of-concept demos
* On-prem AI solutions


## 📜 License

MIT License
Feel free to use, modify, and build upon this project.


## 👤 Author

**Reza Noel**
AI & Web Developer
Focus: Practical AI, Automation, and Internal Tools


