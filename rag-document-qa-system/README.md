# AI-Powered Document Analysis & Question Answering System

A Retrieval-Augmented Generation (RAG) system that enables intelligent document search and question answering using LangChain, FAISS vector stores, and LLM-powered response generation.

## Overview

This system ingests documents (PDFs, text files, web pages), splits and embeds them into a vector store, and uses an LLM to answer questions grounded in the retrieved context — reducing hallucinations and improving factual accuracy.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Documents   │────▶│  Chunking &  │────▶│  FAISS       │
│  (PDF, TXT,  │     │  Embedding   │     │  Vector      │
│   Web)       │     │              │     │  Store       │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
┌──────────────┐     ┌──────────────┐             │
│  User Query  │────▶│  Query       │─────────────┘
│              │     │  Embedding   │     ┌──────────────┐
└──────────────┘     └──────────────┘     │  Top-K       │
                                          │  Retrieval   │
                                          └──────┬───────┘
                                                  │
                     ┌──────────────┐     ┌──────▼───────┐
                     │  Answer +    │◀────│  LLM         │
                     │  Sources     │     │  Generation  │
                     └──────────────┘     └──────────────┘
```

## Project Structure

```
rag-document-qa-system/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration settings
│   ├── document_loader.py     # Load PDFs, text, web pages
│   ├── text_splitter.py       # Chunking strategies
│   ├── embeddings.py          # Embedding model management
│   ├── vector_store.py        # FAISS index operations
│   ├── retriever.py           # Retrieval strategies
│   ├── qa_chain.py            # LLM QA chain with prompt engineering
│   ├── pipeline.py            # End-to-end orchestration
│   └── utils.py               # Utility functions
├── app/
│   └── main.py                # FastAPI web server
├── notebooks/
│   └── exploration.ipynb
├── data/
│   └── README.md
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/bilenteshale32-coder/rag-document-qa-system.git
cd rag-document-qa-system
pip install -r requirements.txt
```

## Quick Start

### Ingest Documents

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()

# Ingest from various sources
pipeline.ingest("data/research_paper.pdf")
pipeline.ingest("data/notes.txt")
pipeline.ingest_url("https://en.wikipedia.org/wiki/Machine_learning")
```

### Ask Questions

```python
result = pipeline.query("What are the key findings of the research paper?")
print(result["answer"])
print("Sources:", result["sources"])
```

### Run the Web API

```bash
uvicorn app.main:app --reload
```

Then visit `http://localhost:8000/docs` for the interactive API.

## Key Features

- **Multi-format ingestion**: PDF, TXT, Markdown, CSV, and web URLs
- **Smart chunking**: Recursive, sentence-aware, and semantic splitting
- **Multiple embedding models**: OpenAI, Hugging Face, or local models
- **FAISS vector store**: Efficient similarity search with persistence
- **Prompt engineering**: Optimized prompts for accurate, grounded answers
- **Source attribution**: Every answer includes source document references
- **FastAPI server**: REST API with streaming support

## Technologies

- Python 3.10+
- LangChain
- FAISS (faiss-cpu)
- Hugging Face Transformers & Sentence-Transformers
- OpenAI API (optional)
- FastAPI & Uvicorn
- PyPDF2 / pdfplumber

## License

MIT License
