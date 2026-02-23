import logging
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached sentence-transformer embeddings model."""
    logger.info("Loading embeddings model: %s", MODEL_NAME)
    return HuggingFaceEmbeddings(model_name=MODEL_NAME)
