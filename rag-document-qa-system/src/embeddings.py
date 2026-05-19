"""
Embedding model management — supports Hugging Face and OpenAI.
"""

import logging
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

from .config import EmbeddingConfig

logger = logging.getLogger(__name__)


def get_embedding_model(config: EmbeddingConfig):
    """Return the configured embedding model."""
    if config.model_type == "huggingface":
        logger.info("Loading HuggingFace embeddings: %s", config.model_name)
        return HuggingFaceEmbeddings(
            model_name=config.model_name,
            model_kwargs={"device": config.device},
            encode_kwargs={"batch_size": config.batch_size, "normalize_embeddings": True},
        )
    elif config.model_type == "openai":
        from langchain_openai import OpenAIEmbeddings

        logger.info("Using OpenAI embeddings")
        return OpenAIEmbeddings(openai_api_key=config.openai_api_key)
    else:
        raise ValueError(f"Unknown embedding type: {config.model_type}")
