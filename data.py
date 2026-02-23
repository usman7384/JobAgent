import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from schemas import IngestResult, Job
from retrieval import pinecone_enabled, upsert_jobs

logger = logging.getLogger(__name__)


@dataclass
class JobStore:
    """Simple in-memory job store."""

    _jobs: dict[str, Job] = field(default_factory=dict)

    def set_jobs(self, jobs: list[Job]) -> None:
        """Replace all stored jobs."""
        self._jobs = {job.id: job for job in jobs}
        logger.info("JobStore: loaded %d jobs", len(self._jobs))

    def get(self, job_id: str) -> Job | None:
        """Return a single job by ID, or None."""
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        """Return all stored jobs."""
        return list(self._jobs.values())

    def get_many(self, job_ids: list[str]) -> list[Job]:
        """Return jobs matching the given IDs."""
        return [self._jobs[jid] for jid in job_ids if jid in self._jobs]


job_store = JobStore()


def load_jobs_from_json(path: str | Path) -> list[Job]:
    """Parse and validate jobs from a JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Jobs file not found: {file_path}")

    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("jobs.json must contain a list of job objects")

    jobs = [Job.model_validate(item) for item in raw]
    logger.info("Loaded %d jobs from %s", len(jobs), file_path)
    return jobs


def simulated_ingest(jobs_path: str | None = None) -> IngestResult:
    """Load jobs from JSON and optionally upsert to Pinecone."""
    resolved = jobs_path or os.getenv("JOBS_JSON_PATH", "./data/jobs.json")
    jobs = load_jobs_from_json(resolved)
    job_store.set_jobs(jobs)

    if pinecone_enabled():
        upsert_jobs(jobs)
        message = "Loaded jobs and upserted embeddings to Pinecone."
    else:
        message = "Loaded jobs into memory. Pinecone not configured."

    logger.info("Ingest: %d jobs from %s", len(jobs), resolved)
    return IngestResult(count=len(jobs), source=str(resolved), message=message)
