"""
Retrieval strategies — vanilla similarity, MMR, and re-ranking.
"""

import logging
from typing import List, Optional

from langchain_core.documents import Document

from .vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class Retriever:
    """Wrap VectorStoreManager with advanced retrieval strategies."""

    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        k: int = 5,
        strategy: str = "similarity",
        diversity_lambda: float = 0.5,
        score_threshold: Optional[float] = None,
    ) -> List[Document]:
        """
        Retrieve documents using the specified strategy.

        Strategies:
            similarity  — plain cosine similarity (default)
            mmr         — Maximal Marginal Relevance for diversity
            threshold   — similarity search filtered by minimum score
        """
        if strategy == "similarity":
            return self.vector_store.similarity_search(query, k=k)

        if strategy == "mmr":
            if self.vector_store.store is None:
                raise RuntimeError("Vector store is empty.")
            return self.vector_store.store.max_marginal_relevance_search(
                query, k=k, lambda_mult=diversity_lambda
            )

        if strategy == "threshold":
            results = self.vector_store.similarity_search_with_score(query, k=k)
            if score_threshold is not None:
                results = [(doc, s) for doc, s in results if s <= score_threshold]
            return [doc for doc, _ in results]

        raise ValueError(f"Unknown retrieval strategy: {strategy}")
