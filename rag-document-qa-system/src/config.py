"""
Configuration for the RAG Document Q&A System.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EmbeddingConfig:
    """Embedding model configuration."""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_type: str = "huggingface"  # "huggingface" | "openai"
    openai_api_key: Optional[str] = None
    device: str = "cpu"
    batch_size: int = 64


@dataclass
class ChunkingConfig:
    """Text splitting configuration."""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    strategy: str = "recursive"  # "recursive" | "sentence" | "semantic"
    separators: List[str] = field(
        default_factory=lambda: ["\n\n", "\n", ". ", " ", ""]
    )


@dataclass
class VectorStoreConfig:
    """FAISS vector store configuration."""
    index_path: str = "vector_store/faiss_index"
    similarity_metric: str = "cosine"  # "cosine" | "l2" | "inner_product"
    top_k: int = 5


@dataclass
class LLMConfig:
    """LLM configuration for answer generation."""
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"
    model_type: str = "huggingface"  # "huggingface" | "openai"
    openai_api_key: Optional[str] = None
    max_new_tokens: int = 512
    temperature: float = 0.1
    top_p: float = 0.9
    context_window: int = 4096


@dataclass
class RAGConfig:
    """Top-level RAG pipeline configuration."""
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    return_sources: bool = True
    max_context_docs: int = 5
    rerank: bool = False
