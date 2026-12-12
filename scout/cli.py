"""Command-line runner that shows the pause/resume loop.

Usage:
    python -m scout.cli "Data Analyst" "Bangalore"
    python -m scout.cli "Engineer" "Karnataka" --save samples/ambiguous_engineer_karnataka

--save writes <name>.json (the structured brief) and <name>.md (readable),
plus <name>.transcript.txt with the questions asked and the answers given.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout.graph import build_graph
from scout.render import to_markdown


def run(role: str, location: str, ask=input, transcript: list | None = None) -> dict:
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
        if transcript is not None:
            transcript.append({"questions": payload["questions"], "answer": answer})
        result = graph.invoke(Command(resume=answer), config)
    return result


def main() -> None:
    load_dotenv()
    args = sys.argv[1:]
    save = None
    if "--save" in args:
        i = args.index("--save")
        save = Path(args[i + 1])
        del args[i : i + 2]
    if len(args) < 2:
        raise SystemExit('Usage: python -m scout.cli "<role>" "<location>" [--save samples/name]')

    transcript: list = []
    result = run(args[0], args[1], transcript=transcript)

    brief = result.get("brief")
    if not brief:
        raise SystemExit("The run finished without a brief; see notes: " + "; ".join(result.get("notes", [])))
    text = to_markdown(brief)
    print("\n" + text)

    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.with_suffix(".json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
        save.with_suffix(".md").write_text(text, encoding="utf-8")
        lines = [f"Request: role={args[0]!r}, location={args[1]!r}", ""]
        for n, t in enumerate(transcript, 1):
            lines += [f"Pause {n}:"] + [f"  Q: {q}" for q in t["questions"]] + [f"  A: {t['answer']}", ""]
        if not transcript:
            lines.append("No clarifying pause: the request was clear.")
        save.with_suffix(".transcript.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved: {save}.json, .md and .transcript.txt")


if __name__ == "__main__":
    main()
