"""
End-to-end RAG Pipeline — ingest, index, query.
"""

import logging
from typing import Dict, List, Optional

from .config import RAGConfig
from .document_loader import MultiFormatLoader
from .text_splitter import SmartTextSplitter
from .vector_store import VectorStoreManager
from .qa_chain import QAChain

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrate the full Retrieval-Augmented Generation workflow."""

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.loader = MultiFormatLoader()
        self.splitter = SmartTextSplitter(self.config.chunking)
        self.vector_store = VectorStoreManager(
            self.config.vector_store,
            self.config.embedding,
        )
        self.qa_chain = QAChain(self.config.llm)
        self.chat_history: List[Dict] = []

    # ── ingestion ────────────────────────────────────────────────────────

    def ingest(self, file_path: str):
        """Ingest a single file into the vector store."""
        docs = self.loader.load_file(file_path)
        chunks = self.splitter.split(docs)
        self.vector_store.add_documents(chunks)
        logger.info(
            "Ingested %s → %d chunks (%d total in store)",
            file_path,
            len(chunks),
            self.vector_store.num_documents,
        )

    def ingest_directory(self, dir_path: str, extensions: Optional[List[str]] = None):
        """Ingest all supported files from a directory."""
        docs = self.loader.load_directory(dir_path, extensions=extensions)
        chunks = self.splitter.split(docs)
        self.vector_store.add_documents(chunks)
        logger.info(
            "Ingested directory %s → %d chunks (%d total in store)",
            dir_path,
            len(chunks),
            self.vector_store.num_documents,
        )

    def ingest_url(self, url: str):
        """Ingest content from a web URL."""
        docs = self.loader.load_url(url)
        chunks = self.splitter.split(docs)
        self.vector_store.add_documents(chunks)
        logger.info("Ingested URL %s → %d chunks", url, len(chunks))

    # ── querying ─────────────────────────────────────────────────────────

    def query(self, question: str, k: Optional[int] = None) -> Dict:
        """Ask a question and get a grounded answer."""
        k = k or self.config.max_context_docs
        documents = self.vector_store.similarity_search(question, k=k)

        result = self.qa_chain.answer(
            question=question,
            documents=documents,
            return_sources=self.config.return_sources,
        )

        # Update chat history
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": result["answer"]})

        return result

    def query_with_scores(self, question: str, k: Optional[int] = None) -> Dict:
        """Query with similarity scores for transparency."""
        k = k or self.config.max_context_docs
        results_with_scores = self.vector_store.similarity_search_with_score(question, k=k)
        documents = [doc for doc, _ in results_with_scores]
        scores = [float(score) for _, score in results_with_scores]

        result = self.qa_chain.answer(question=question, documents=documents)
        result["similarity_scores"] = scores
        return result

    def chat(self, question: str) -> Dict:
        """Multi-turn conversational Q&A."""
        documents = self.vector_store.similarity_search(
            question, k=self.config.max_context_docs
        )
        result = self.qa_chain.answer_with_history(
            question=question,
            documents=documents,
            chat_history=self.chat_history,
        )
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": result["answer"]})
        return result

    # ── persistence ──────────────────────────────────────────────────────

    def save_index(self, path: Optional[str] = None):
        self.vector_store.save(path)

    def load_index(self, path: Optional[str] = None):
        self.vector_store.load(path)

    def clear_history(self):
        self.chat_history.clear()

    @property
    def num_indexed_documents(self) -> int:
        return self.vector_store.num_documents
