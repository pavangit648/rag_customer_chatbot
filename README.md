# **Nimbus Cart Customer Support RAG Chatbot**

A Retrieval-Augmented Generation (RAG) customer support assistant built with **Streamlit**, **LangChain**, **FAISS**, **Hugging Face**, and **Groq**. The application ingests the **Nimbus Cart Customer Support Policy Handbook** (`customer_support.pdf`), indexes policy sections into a local vector database, and answers customer queries about orders, accounts, refunds, and shipping strictly from verified documentation.

## Key Features
* **Document Ingestion & Chunking:** Parses `customer_support.pdf` using `PyPDFLoader` and splits text into overlapping semantic chunks (`chunk_size=500`, `chunk_overlap=50`) via `RecursiveCharacterTextSplitter`.
* **Dense Semantic Retrieval:** Generates vector embeddings using Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` and performs top-$k$ (`k=3`) similarity search in **FAISS**.
* **Low-Latency Grounded Generation:** Queries Groq's `openai/gpt-oss-120b` model (`temperature=0`) with strict context-only prompt guardrails—automatically returning a fallback message when an answer is absent from the policy handbook.
* **Interactive Streamlit Interface:** Clean web UI (`st.form`) with secure API key handling via `.streamlit/secrets.toml`.

## RAG Pipeline Architecture
```text
Nimbus Cart Policy PDF (customer_support.pdf)
        │
        ▼
┌───────────────────────────────┐
│  PyPDFLoader + Text Splitter  │ ──► Splits handbook into 500-char chunks (50 overlap)
└───────────────────────────────┘
        │
        ▼
┌───────────────────────────────┐
│  HuggingFace Embeddings +     │ ──► Encodes with all-MiniLM-L6-v2 & indexes in FAISS
│  FAISS Vector Store           │
└───────────────────────────────┘
        │
        ▼ (Top-3 Relevant Policy Chunks)
┌───────────────────────────────┐
│  Groq LLM (openai/gpt-oss-120b)│ ──► Synthesizes grounded answer in Streamlit UI
└───────────────────────────────┘
