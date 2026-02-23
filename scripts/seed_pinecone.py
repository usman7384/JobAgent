import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

from data import load_jobs_from_json
from retrieval import upsert_jobs


def main() -> None:
    load_dotenv()
    jobs = load_jobs_from_json(os.getenv("JOBS_JSON_PATH", "./jobs.json"))
    upsert_jobs(jobs)
    print(f"Seeded Pinecone with {len(jobs)} jobs.")


if __name__ == "__main__":
    main()
