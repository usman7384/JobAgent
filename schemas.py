from pydantic import BaseModel, Field


class Job(BaseModel):
    """A job listing."""
    id: str
    title: str
    company: str
    description: str
    url: str
    posted_at: str | None = None
    skills: list[str] = Field(default_factory=list)
    location: str | None = None


class JobSnippet(BaseModel):
    """Lightweight job preview returned by search."""
    job_id: str
    title: str
    company: str
    snippet: str
    score: float | None = None


class CoverLetterOutput(BaseModel):
    """Generated cover letter content."""
    title: str
    body: str


class IngestResult(BaseModel):
    """Result of the job ingestion process."""
    count: int
    source: str
    message: str


class RankedJob(BaseModel):
    """A single job with its ranking info."""
    job_id: str
    rank: int
    score: float = Field(..., ge=0.0, le=10.0)
    reason: str


class RankingResult(BaseModel):
    """Container for LLM-structured ranking output."""
    ranked_jobs: list[RankedJob]
