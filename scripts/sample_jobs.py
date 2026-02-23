import json
from pathlib import Path

SAMPLE_JOBS = [
    {
        "id": "job-101",
        "title": "AI Engineer",
        "company": "Blue Coast Robotics",
        "description": "Build NLP and vision models for robotics platforms.",
        "url": "https://example.com/jobs/job-101",
        "posted_at": "2026-02-20",
        "skills": ["python", "pytorch", "nlp"],
        "location": "Nice, France",
    },
    {
        "id": "job-102",
        "title": "ML Platform Engineer",
        "company": "Azur Cloud",
        "description": "Design MLOps pipelines and deployment tooling.",
        "url": "https://example.com/jobs/job-102",
        "posted_at": "2026-02-21",
        "skills": ["mlops", "docker", "kubernetes"],
        "location": "Remote",
    },
]


def main() -> None:
    target = Path("./jobs.json")
    target.write_text(json.dumps(SAMPLE_JOBS, indent=2), encoding="utf-8")
    print(f"Wrote {len(SAMPLE_JOBS)} sample jobs to {target}")


if __name__ == "__main__":
    main()
