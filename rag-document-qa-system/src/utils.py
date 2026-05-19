"""
Utility functions for the RAG Document Q&A System.
"""

import logging
import os
import sys
import time
from typing import Dict, List


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(__name__)


def timer(func):
    """Decorator to time function execution."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logging.getLogger(__name__).info(
            "%s completed in %.2fs", func.__name__, elapsed
        )
        return result
    return wrapper


def format_answer(result: Dict) -> str:
    """Pretty-format a QA result for console display."""
    lines = [
        f"\n{'='*60}",
        f"  Question: {result['question']}",
        f"{'='*60}",
        f"\n{result['answer']}\n",
    ]
    if "sources" in result:
        lines.append("  Sources:")
        for src in result["sources"]:
            page_info = f", Page {src['page']}" if src.get("page") else ""
            lines.append(f"    - {src['source']}{page_info}")
    if "similarity_scores" in result:
        lines.append(f"\n  Similarity scores: {result['similarity_scores']}")
    lines.append(f"{'='*60}\n")
    return "\n".join(lines)


def get_env_or_raise(key: str) -> str:
    """Get an environment variable or raise a clear error."""
    value = os.environ.get(key)
    if not value:
        raise EnvironmentError(
            f"Environment variable '{key}' is required but not set."
        )
    return value
