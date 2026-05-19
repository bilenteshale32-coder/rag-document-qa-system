"""Unit tests for the RAG Document Q&A System."""

import pytest
from src.config import RAGConfig, EmbeddingConfig, ChunkingConfig
from src.text_splitter import SmartTextSplitter
from langchain_core.documents import Document


class TestConfig:
    def test_default_rag_config(self):
        cfg = RAGConfig()
        assert cfg.embedding.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert cfg.chunking.chunk_size == 1000
        assert cfg.vector_store.top_k == 5

    def test_custom_chunking(self):
        cfg = ChunkingConfig(chunk_size=500, chunk_overlap=50)
        assert cfg.chunk_size == 500
        assert cfg.chunk_overlap == 50


class TestTextSplitter:
    def test_recursive_split(self):
        cfg = ChunkingConfig(chunk_size=100, chunk_overlap=20)
        splitter = SmartTextSplitter(cfg)
        docs = [Document(page_content="Hello world. " * 50, metadata={"source": "test"})]
        chunks = splitter.split(docs)
        assert len(chunks) > 1
        assert all("chunk_index" in c.metadata for c in chunks)

    def test_empty_document(self):
        cfg = ChunkingConfig(chunk_size=100, chunk_overlap=20)
        splitter = SmartTextSplitter(cfg)
        docs = [Document(page_content="Short text.", metadata={"source": "test"})]
        chunks = splitter.split(docs)
        assert len(chunks) >= 1

    def test_preserves_metadata(self):
        cfg = ChunkingConfig(chunk_size=50, chunk_overlap=10)
        splitter = SmartTextSplitter(cfg)
        docs = [Document(page_content="A " * 100, metadata={"source": "file.pdf", "page": 1})]
        chunks = splitter.split(docs)
        for chunk in chunks:
            assert chunk.metadata["source"] == "file.pdf"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
