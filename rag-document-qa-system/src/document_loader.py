"""
Document loaders for multiple file formats and web sources.
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
    DirectoryLoader,
)

logger = logging.getLogger(__name__)

LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".csv": CSVLoader,
    ".md": UnstructuredMarkdownLoader,
}


class MultiFormatLoader:
    """Load documents from files, directories, and URLs."""

    def load_file(self, file_path: str) -> List[Document]:
        """Load a single file based on its extension."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        loader_cls = LOADER_MAP.get(ext)
        if loader_cls is None:
            raise ValueError(f"Unsupported file type: {ext}")

        logger.info("Loading %s with %s", file_path, loader_cls.__name__)
        loader = loader_cls(str(path))
        docs = loader.load()

        # Attach metadata
        for doc in docs:
            doc.metadata.setdefault("source", str(path))
            doc.metadata.setdefault("file_type", ext)

        logger.info("Loaded %d document chunks from %s", len(docs), path.name)
        return docs

    def load_directory(
        self,
        dir_path: str,
        glob_pattern: str = "**/*.*",
        extensions: Optional[List[str]] = None,
    ) -> List[Document]:
        """Load all supported files from a directory."""
        path = Path(dir_path)
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        all_docs: List[Document] = []
        for file_path in path.rglob("*"):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if extensions and ext not in extensions:
                continue
            if ext not in LOADER_MAP:
                continue
            try:
                docs = self.load_file(str(file_path))
                all_docs.extend(docs)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", file_path, exc)

        logger.info("Loaded %d total chunks from directory %s", len(all_docs), dir_path)
        return all_docs

    def load_url(self, url: str) -> List[Document]:
        """Load content from a web URL."""
        logger.info("Loading URL: %s", url)
        loader = WebBaseLoader(url)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = url
            doc.metadata["file_type"] = "web"
        logger.info("Loaded %d chunks from URL", len(docs))
        return docs

    def load_urls(self, urls: List[str]) -> List[Document]:
        """Load content from multiple URLs."""
        all_docs: List[Document] = []
        for url in urls:
            try:
                docs = self.load_url(url)
                all_docs.extend(docs)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", url, exc)
        return all_docs
