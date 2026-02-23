import logging
import os
from pathlib import Path

from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI

Path("logs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/agentic_letters.log"),
    ],
)
logger = logging.getLogger(__name__)

from tools import (
    generate_cover_letter,
    get_job_details,
    ingest_jobs,
    rank_jobs,
    search_jobs,
)

SYSTEM_PROMPT = """
You are a CV-driven job assistant. Generate ONE cover letter for the TOP job match.

Workflow (call each tool exactly once, in order):
1. ingest_jobs()          — load available jobs
2. search_jobs(cv_text)   — find CV-matching jobs
3. rank_jobs(job_ids, cv_text) — rank matches, take only rank=1
4. get_job_details(job_id)     — fetch full details of top job
5. generate_cover_letter(job_id, cv_text) — produce the letter
6. STOP — do not call any more tools or repeat steps
""".strip()


def build_agent():
    """Build and return the LangChain agent with all tools."""
    model_name = os.getenv("MISTRAL_MODEL", "mistral-medium-latest")
    model = ChatMistralAI(model=model_name)

    tools = [
        ingest_jobs,
        search_jobs,
        rank_jobs,
        get_job_details,
        generate_cover_letter,
    ]

    agent = create_agent(model=model, tools=tools, system_prompt=SYSTEM_PROMPT)
    logger.info("Agent built with %d tools (model=%s)", len(tools), model_name)
    return agent
