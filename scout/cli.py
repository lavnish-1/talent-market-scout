"""Command-line runner that shows the pause/resume loop.

Usage:  python -m scout.cli "Data Analyst" "Bangalore"
"""

from __future__ import annotations

import sys
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout.graph import build_graph


def run(role: str, location: str, ask=input) -> dict:
    graph = build_graph(checkpointer=MemorySaver())
    # The thread_id is what lets a paused run resume where it stopped.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"raw_request": {"role": role, "location": location}}, config)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print("\nThe agent needs a little more information:")
        for i, q in enumerate(payload["questions"], 1):
            print(f"  {i}. {q}")
        answer = ask("Your answer> ")
        result = graph.invoke(Command(resume=answer), config)
    return result


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 3:
        raise SystemExit('Usage: python -m scout.cli "<role>" "<location>"')
    result = run(sys.argv[1], sys.argv[2])

    print("\n--- Run summary ---")
    print("Understood request:", result.get("request"))
    print("Postings (unique):", len(result.get("postings", [])))
    print("Relevant postings:", result.get("relevant_count"))
    for note in result.get("notes", []):
        print(" -", note)
    for a in result.get("assumptions", []):
        print(" * assumption:", a)


if __name__ == "__main__":
    main()
