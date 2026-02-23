import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent import build_agent

logger = logging.getLogger(__name__)

COVERLETTERS_DIR = Path("./coverletters")


def load_cv_text(cv_path: str | None, cv_text: str | None) -> str:
    """Return CV content from direct text or a file path."""
    if cv_text:
        return cv_text.strip()

    if not cv_path:
        raise ValueError("CV text or CV path is required.")

    path = Path(cv_path)
    if not path.exists():
        raise FileNotFoundError(f"CV path not found: {path}")

    return path.read_text(encoding="utf-8").strip()


def build_user_message(cv_text: str, user_prompt: str) -> str:
    """Combine CV and user request into a single agent message."""
    return (
        "You are given a CV. Use it to ingest jobs, search and rank by CV fit, "
        "and generate a cover letter for the top job.\n\n"
        f"CV_TEXT:\n{cv_text}\n\n"
        f"USER_REQUEST:\n{user_prompt}"
    )


def _extract_content(payload) -> str | None:
    """Pull printable text out of a streaming event payload."""
    if payload is None:
        return None
    if isinstance(payload, dict):
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            last = messages[-1]
            content = last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
            if content:
                return content
        for key in ("content", "output", "text", "delta"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _workflow_completed() -> bool:
    """Check whether a cover letter file was created in the last 60 seconds."""
    if not COVERLETTERS_DIR.exists():
        return False
    now = datetime.now()
    return any(
        (now - datetime.fromtimestamp(f.stat().st_mtime)).total_seconds() < 60
        for f in COVERLETTERS_DIR.glob("*.txt")
    )


def stream_agent(agent, user_message: str) -> None:
    """Run the agent with streaming output, falling back to invoke if needed."""
    if not hasattr(agent, "stream"):
        result = agent.invoke({"messages": [("user", user_message)]})
        print(result)
        return

    printed_any = False
    try:
        for event in agent.stream(
            {"messages": [("user", user_message)]}, stream_mode="messages"
        ):
            if isinstance(event, str):
                content = event
            else:
                payload = (
                    event
                    if isinstance(event, dict)
                    else event[1] if isinstance(event, tuple) and len(event) >= 2 and isinstance(event[1], dict) else None
                )
                content = _extract_content(payload)

            if content:
                printed_any = True
                print(content, end="", flush=True)

        print()
    except TypeError as exc:
        logger.warning("Stream failed (%s), falling back to invoke", exc)
        result = agent.invoke({"messages": [("user", user_message)]})
        print(result)
        return

    if not printed_any and not _workflow_completed():
        logger.info("No streamed content; retrying with invoke")
        result = agent.invoke({"messages": [("user", user_message)]})
        print(result)


def main() -> None:
    """Parse args, load CV, build agent, and run."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run the CV-driven agent.")
    parser.add_argument("--cv-path", default=os.getenv("CV_PATH"))
    parser.add_argument("--cv-text", default=None)
    parser.add_argument(
        "--prompt",
        default=(
            "Use my CV to ingest jobs, search jobs matching my CV, "
            "rank them by fit, and generate a cover letter for the top one."
        ),
    )
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    cv_text = load_cv_text(args.cv_path, args.cv_text)
    user_message = build_user_message(cv_text, args.prompt)
    agent = build_agent()

    if args.stream:
        stream_agent(agent, user_message)
    else:
        result = agent.invoke({"messages": [("user", user_message)]})
        print(result)

    logger.info("Done — cover letters saved to %s", COVERLETTERS_DIR)


if __name__ == "__main__":
    main()
