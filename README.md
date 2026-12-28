# RAG Document Intelligence — Structured Document Analysis Pipeline

> Semantic search and fully-sourced Q&A over ESG reports, legal texts and regulatory documents using LangChain, Groq/Gemini, ChromaDB and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green)](https://langchain.com)
[![Groq](https://img.shields.io/badge/Groq-API-orange)](https://groq.com)
[![Live Demo](https://img.shields.io/badge/Demo-Live-brightgreen)](https://rag-document-intelligence-2dkrcn85yperhuxoqg6p6g.streamlit.app/)

**Live application:** https://rag-document-intelligence-2dkrcn85yperhuxoqg6p6g.streamlit.app/

---

## Overview

NGOs, citizens and SMEs struggle to navigate thousands of pages of legal documents, ESG impact reports, and complex administrative regulations. This RAG pipeline lets users query large document corpora in natural language with cited answers — and degrades gracefully to an extractive mode when no API key is configured.

---

## Architecture

```
Input Documents (PDF, DOCX, TXT)
    |
RecursiveCharacterTextSplitter (configurable chunk size / overlap)
    |
HuggingFace Embeddings (sentence-transformers, multilingual)
    |
ChromaDB Vector Store (persistent index)
    |
Top-k retrieval + LLM generation
    |
Groq (openai/gpt-oss-120b) or Gemini — cited answer generation
    |
Streamlit Interface — Q&A with source citations
    |
Fallback: extractive answer (no API key required)
```

---

## Key Features

- **Sourced answers** — every response cites the document segments used.
- **Multi-provider LLM** — single API key field auto-detects Groq (`gsk_…`) or Gemini; optional extractive mode without any key.
- **Multi-format ingestion** — PDF, DOCX, TXT (up to 200 MB per file).
- **Persistent vector index** — ChromaDB collection is reused between sessions; no re-embedding required.
- **Advanced settings** — model, chunk size, overlap and top-k are configurable in a collapsed sidebar panel.
- **Shared design system** — UI built on the [`theme-kit`](https://github.com/KalsoumDS/theme-kit) package shared across all projects.

---

## Installation

```bash
git clone https://github.com/KalsoumDS/RAG-Document-Intelligence.git
cd RAG-Document-Intelligence
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Optional: set `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env` or in the app sidebar for LLM-generated answers.

---

## Tests

```bash
pytest tests/ -v
```

CI runs `ruff` lint + `pytest` on Python 3.10/3.11 via GitHub Actions.

---

## Technologies

- Python 3.10+, LangChain, ChromaDB, sentence-transformers
- Groq / Gemini APIs, Streamlit, pypdf, python-docx
- theme-kit (shared Streamlit design system)

---

## Author

Oumou Kaltoum Sall — Data Scientist & ML Engineer  
[Portfolio](https://portfolio-oumou-kaltoum.vercel.app) · [GitHub](https://github.com/KalsoumDS)
