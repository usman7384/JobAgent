import logging
import os
import time
from datetime import datetime
from pathlib import Path

from langchain.tools import tool
from langchain_mistralai import ChatMistralAI

from data import job_store, simulated_ingest
from ranking import rank_by_cv_fit
from retrieval import pinecone_enabled, query_by_cv, search_by_cv
from schemas import CoverLetterOutput, JobSnippet

logger = logging.getLogger(__name__)

COVER_LETTERS_DIR = Path("./coverletters")


@tool
def ingest_jobs() -> dict:
    """Load jobs from the JSON file and optionally upsert to Pinecone."""
    return simulated_ingest().model_dump()


@tool
def search_jobs(cv_text: str, top_k: int = 10) -> list[dict]:
    """Search for jobs matching the CV via Pinecone or in-memory fallback."""
    if pinecone_enabled():
        matches = query_by_cv(cv_text, top_k=top_k)
        snippets = [
            JobSnippet(
                job_id=m.get("id", ""),
                title=(m.get("metadata") or {}).get("title", ""),
                company=(m.get("metadata") or {}).get("company", ""),
                snippet=((m.get("metadata") or {}).get("description", "") or "")[:220],
                score=m.get("score"),
            ).model_dump()
            for m in matches
        ]
    else:
        scored = search_by_cv(cv_text, job_store.list_jobs(), top_k=top_k)
        snippets = [
            JobSnippet(
                job_id=job.id,
                title=job.title,
                company=job.company,
                snippet=job.description[:220],
                score=score,
            ).model_dump()
            for job, score in scored
        ]

    logger.info("Search returned %d matches", len(snippets))
    return snippets


@tool
def rank_jobs(job_ids: list[str], cv_text: str) -> list[dict]:
    """Rank jobs by CV fit. Returns the top 2 matches."""
    jobs = job_store.get_many(job_ids)
    ranked = rank_by_cv_fit(job_ids, cv_text, jobs)[:2]
    logger.info("Ranked %d jobs, returning top %d", len(jobs), len(ranked))
    return [r.model_dump() for r in ranked]


@tool
def get_job_details(job_id: str) -> dict:
    """Return full details for a single job."""
    job = job_store.get(job_id)
    if not job:
        return {"error": f"Job not found: {job_id}"}
    return job.model_dump()


def _save_cover_letter(payload: dict, job) -> None:
    """Persist the cover letter to the coverletters/ directory."""
    COVER_LETTERS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = lambda s: s.replace(" ", "_").replace("/", "_")[:30]
    filename = f"{timestamp}_{safe(job.company)}_{safe(job.title)}.txt"
    filepath = COVER_LETTERS_DIR / filename

    content = (
        f"{payload['title']}\n"
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"Company: {job.company}\n"
        f"Job URL: {job.url}\n\n---\n\n"
        f"{payload['body']}\n"
    )
    filepath.write_text(content, encoding="utf-8")
    logger.info("Cover letter saved to %s", filepath)
    payload["file_path"] = str(filepath.absolute())
    payload["file_saved"] = True


@tool
def generate_cover_letter(
    job_id: str,
    cv_text: str,
    tone: str = "professional",
    length: str = "medium",
) -> dict:
    """Generate a cover letter for a job using the candidate's CV."""
    job = job_store.get(job_id)
    if not job:
        return {"error": f"Job not found: {job_id}"}

    model = ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-medium-latest"))
    prompt = (
        "Write a cover letter for the job below using the candidate CV.\n\n"
        f"Tone: {tone}\nLength: {length}\n\n"
        f"Job Title: {job.title}\nCompany: {job.company}\n"
        f"Description: {job.description}\n\nCV:\n{cv_text}\n"
    )

    response = model.invoke(prompt)
    time.sleep(2)

    body = getattr(response, "content", str(response)).strip()
    output = CoverLetterOutput(
        title=f"Cover Letter - {job.title} at {job.company}",
        body=body,
    )
    payload = output.model_dump()

    try:
        _save_cover_letter(payload, job)
    except Exception as e:
        logger.error("Failed to save cover letter: %s", e)
        payload["file_saved"] = False
        payload["file_error"] = str(e)

    payload["workflow_complete"] = True
    logger.info("Cover letter generated for %s at %s", job.title, job.company)
    return payload
