"""
FAISS vector store with persistence and search operations.
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from .config import VectorStoreConfig
from .embeddings import get_embedding_model, EmbeddingConfig

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manage a FAISS-backed vector store."""

    def __init__(
        self,
        vector_config: VectorStoreConfig,
        embedding_config: EmbeddingConfig,
    ):
        self.config = vector_config
        self.embedding_model = get_embedding_model(embedding_config)
        self.store: Optional[FAISS] = None

    # ── build / update ───────────────────────────────────────────────────

    def create_from_documents(self, documents: List[Document]):
        """Create a new FAISS index from a list of document chunks."""
        logger.info("Creating FAISS index from %d documents …", len(documents))
        self.store = FAISS.from_documents(documents, self.embedding_model)
        logger.info("Index created.")

    def add_documents(self, documents: List[Document]):
        """Add documents to an existing index."""
        if self.store is None:
            self.create_from_documents(documents)
            return
        self.store.add_documents(documents)
        logger.info("Added %d documents to existing index.", len(documents))

    # ── search ───────────────────────────────────────────────────────────

    def similarity_search(
        self, query: str, k: Optional[int] = None
    ) -> List[Document]:
        """Return the top-k most similar documents."""
        if self.store is None:
            raise RuntimeError("Vector store is empty — ingest documents first.")
        k = k or self.config.top_k
        return self.store.similarity_search(query, k=k)

    def similarity_search_with_score(
        self, query: str, k: Optional[int] = None
    ) -> List[tuple]:
        """Return (document, score) pairs."""
        if self.store is None:
            raise RuntimeError("Vector store is empty — ingest documents first.")
        k = k or self.config.top_k
        return self.store.similarity_search_with_score(query, k=k)

    # ── persistence ──────────────────────────────────────────────────────

    def save(self, path: Optional[str] = None):
        """Persist the FAISS index to disk."""
        save_path = path or self.config.index_path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        self.store.save_local(save_path)
        logger.info("Vector store saved to %s", save_path)

    def load(self, path: Optional[str] = None):
        """Load a FAISS index from disk."""
        load_path = path or self.config.index_path
        self.store = FAISS.load_local(
            load_path,
            self.embedding_model,
            allow_dangerous_deserialization=True,
        )
        logger.info("Vector store loaded from %s", load_path)

    # ── info ─────────────────────────────────────────────────────────────

    @property
    def num_documents(self) -> int:
        if self.store is None:
            return 0
        return self.store.index.ntotal
