import logging
import math
import os
from typing import Any

from embeddings import get_embeddings
from schemas import Job

logger = logging.getLogger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _job_text(job: Job) -> str:
    """Combine job fields into a single searchable string."""
    return f"{job.title}\n{job.company}\n{job.description}"


def search_by_cv(
    cv_text: str, jobs: list[Job], top_k: int = 10
) -> list[tuple[Job, float]]:
    """Rank jobs by embedding similarity to the CV text."""
    embeddings = get_embeddings()
    job_vectors = embeddings.embed_documents([_job_text(j) for j in jobs])
    cv_vector = embeddings.embed_query(cv_text)

    scored = [
        (job, _cosine_similarity(cv_vector, vec))
        for job, vec in zip(jobs, job_vectors)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    logger.info("In-memory search: returning top %d of %d jobs", min(top_k, len(scored)), len(scored))
    return scored[:top_k]


# ── Pinecone helpers ─────────────────────────────────────────────

def pinecone_enabled() -> bool:
    """True when all required Pinecone env vars are set."""
    return bool(
        os.getenv("PINECONE_API_KEY")
        and os.getenv("PINECONE_INDEX_NAME")
        and os.getenv("PINECONE_ENV")
    )


def _get_pinecone_index(dimension: int = 384):
    """Get or create a Pinecone index."""
    try:
        from pinecone import Pinecone, ServerlessSpec
    except ImportError as exc:
        raise RuntimeError("pinecone-client is not installed") from exc

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    region = os.getenv("PINECONE_ENV")
    cloud = os.getenv("PINECONE_CLOUD", "aws")

    if not all([api_key, index_name, region]):
        raise RuntimeError("Pinecone environment variables are missing")

    pc = Pinecone(api_key=api_key)
    listed = pc.list_indexes()
    existing = (
        set(listed.names())
        if hasattr(listed, "names")
        else {item["name"] if isinstance(item, dict) else item.name for item in listed}
    )

    if index_name not in existing:
        logger.info("Creating Pinecone index: %s", index_name)
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )

    return pc.Index(index_name)


def upsert_jobs(jobs: list[Job]) -> None:
    """Upsert job embeddings to Pinecone."""
    embeddings = get_embeddings()
    texts = [_job_text(j) for j in jobs]
    vectors = embeddings.embed_documents(texts)
    index = _get_pinecone_index(dimension=len(vectors[0]) if vectors else 384)

    payload = [
        (
            job.id,
            vec,
            {
                "title": job.title,
                "company": job.company,
                "description": job.description,
                "url": job.url,
                "posted_at": job.posted_at,
                "location": job.location,
            },
        )
        for job, vec in zip(jobs, vectors)
    ]

    if payload:
        index.upsert(vectors=payload)
        logger.info("Upserted %d vectors to Pinecone", len(payload))


def query_by_cv(cv_text: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Query Pinecone for jobs matching the CV."""
    embeddings = get_embeddings()
    cv_vector = embeddings.embed_query(cv_text)
    index = _get_pinecone_index(dimension=len(cv_vector))

    results = index.query(vector=cv_vector, top_k=top_k, include_metadata=True)
    matches = getattr(results, "matches", None) or results.get("matches", [])
    logger.info("Pinecone query returned %d matches", len(matches))
    return matches
