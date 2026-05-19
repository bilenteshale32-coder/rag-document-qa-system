"""
FastAPI REST API for the RAG Document Q&A System.
"""

import os
import tempfile
import logging
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.pipeline import RAGPipeline
from src.config import RAGConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document Q&A API",
    description="Upload documents, ask questions, get AI-powered answers with source attribution.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline = RAGPipeline(RAGConfig())


# ── Request / Response Models ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5

class ChatRequest(BaseModel):
    question: str

class IngestURLRequest(BaseModel):
    url: str

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: Optional[List[dict]] = None
    num_sources: int

class StatusResponse(BaseModel):
    status: str
    indexed_documents: int


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", response_model=StatusResponse)
async def root():
    return StatusResponse(
        status="running",
        indexed_documents=pipeline.num_indexed_documents,
    )


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """Upload and ingest a document (PDF, TXT, MD, CSV)."""
    allowed = {".pdf", ".txt", ".md", ".csv"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pipeline.ingest(tmp_path)
    finally:
        os.unlink(tmp_path)

    return {
        "message": f"Ingested {file.filename}",
        "indexed_documents": pipeline.num_indexed_documents,
    }


@app.post("/ingest/url")
async def ingest_url(request: IngestURLRequest):
    """Ingest content from a web URL."""
    pipeline.ingest_url(request.url)
    return {
        "message": f"Ingested {request.url}",
        "indexed_documents": pipeline.num_indexed_documents,
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Ask a single question."""
    if pipeline.num_indexed_documents == 0:
        raise HTTPException(400, "No documents indexed. Ingest documents first.")
    result = pipeline.query(request.question, k=request.top_k)
    return QueryResponse(
        question=result["question"],
        answer=result["answer"],
        sources=result.get("sources"),
        num_sources=result["num_sources"],
    )


@app.post("/chat", response_model=QueryResponse)
async def chat(request: ChatRequest):
    """Multi-turn conversational Q&A (maintains history per session)."""
    if pipeline.num_indexed_documents == 0:
        raise HTTPException(400, "No documents indexed. Ingest documents first.")
    result = pipeline.chat(request.question)
    return QueryResponse(
        question=result["question"],
        answer=result["answer"],
        sources=result.get("sources"),
        num_sources=result["num_sources"],
    )


@app.post("/chat/clear")
async def clear_chat():
    """Clear conversation history."""
    pipeline.clear_history()
    return {"message": "Chat history cleared."}


@app.get("/status", response_model=StatusResponse)
async def status():
    return StatusResponse(
        status="running",
        indexed_documents=pipeline.num_indexed_documents,
    )
