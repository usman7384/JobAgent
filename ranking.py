import logging
import os
import time

from langchain_mistralai import ChatMistralAI

from embeddings import get_embeddings
from schemas import Job, RankedJob, RankingResult

logger = logging.getLogger(__name__)


def _rank_by_similarity(cv_text: str, jobs: list[Job]) -> list[RankedJob]:
    """Fallback: rank jobs using embedding cosine similarity."""
    embeddings = get_embeddings()
    job_texts = [f"{j.title}\n{j.company}\n{j.description}" for j in jobs]
    job_vectors = embeddings.embed_documents(job_texts)
    cv_vector = embeddings.embed_query(cv_text)

    def cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        return dot / (na * nb) if na and nb else 0.0

    scored = sorted(
        ((job, cosine(cv_vector, vec)) for job, vec in zip(jobs, job_vectors)),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        RankedJob(
            job_id=job.id,
            rank=idx,
            score=round(score * 10, 2),
            reason="Ranked by embedding similarity.",
        )
        for idx, (job, score) in enumerate(scored, start=1)
    ]


def rank_by_cv_fit(
    job_ids: list[str], cv_text: str, jobs: list[Job]
) -> list[RankedJob]:
    """Rank jobs using Mistral structured output; falls back to similarity."""
    if not jobs:
        return []

    model_name = os.getenv("MISTRAL_MODEL", "mistral-medium-latest")
    model = ChatMistralAI(model=model_name)

    prompt = "You are ranking jobs by CV fit.\n\nCV:\n" + cv_text + "\n\nJobs:\n"
    for job in jobs:
        prompt += (
            f"ID: {job.id}\nTitle: {job.title}\nCompany: {job.company}\n"
            f"Description: {job.description}\n\n"
        )
    prompt += "Return a ranked list with score 0-10 and a brief reason for each job."

    try:
        result: RankingResult = model.with_structured_output(RankingResult).invoke(prompt)
        time.sleep(2)
        logger.info("Ranked %d jobs via LLM", len(result.ranked_jobs))
        return result.ranked_jobs
    except Exception as e:
        logger.warning("LLM ranking failed (%s), falling back to similarity", e)
        return _rank_by_similarity(cv_text, jobs)
