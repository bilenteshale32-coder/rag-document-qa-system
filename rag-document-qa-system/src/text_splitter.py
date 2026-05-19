"""
Text chunking strategies for optimal retrieval.
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
)

from .config import ChunkingConfig

logger = logging.getLogger(__name__)


class SmartTextSplitter:
    """Flexible text splitter with multiple strategies."""

    def __init__(self, config: ChunkingConfig):
        self.config = config
        self.splitter = self._build_splitter()

    def _build_splitter(self):
        if self.config.strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                separators=self.config.separators,
                length_function=len,
            )
        elif self.config.strategy == "sentence":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            )
        elif self.config.strategy == "token":
            return TokenTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {self.config.strategy}")

    def split(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks, preserving metadata."""
        chunks = self.splitter.split_documents(documents)

        # Add chunk index metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_total"] = len(chunks)

        logger.info(
            "Split %d documents into %d chunks (size=%d, overlap=%d)",
            len(documents),
            len(chunks),
            self.config.chunk_size,
            self.config.chunk_overlap,
        )
        return chunks
