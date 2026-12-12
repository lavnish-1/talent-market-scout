"""The typed graph state.

Every field has one owner (the node that writes it) and one reason to exist.
Fields marked with a reducer are *merged* across node updates instead of
overwritten.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


def posting_key(p: dict) -> tuple:
    """Identity of a posting for de-duplication.

    The same job is often listed on several boards with different links, so we
    key on title + company + location. If all three are empty we fall back to
    the link so that we never merge unrelated empty rows.
    """
    key = (
        (p.get("title") or "").strip().lower(),
        (p.get("company") or "").strip().lower(),
        (p.get("location") or "").strip().lower(),
    )
    if key == ("", "", ""):
        return ("link", p.get("link") or "")
    return key


def merge_postings(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Reducer: append new postings, skipping ones we already hold."""
    out = list(left or [])
    seen = {posting_key(p) for p in out}
    for p in right or []:
        k = posting_key(p)
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


class ScoutState(TypedDict, total=False):
    # Input as the user typed it: role, location and optional details.
    raw_request: dict

    # The request as the agent currently understands it (normalised, and
    # updated with the user's answers). Written by check_clarity.
    request: dict

    # Human-in-the-loop bookkeeping.
    needs_clarification: bool      # drives the first routing decision
    questions: list[str]           # the 1-3 questions shown to the user
    clarify_rounds: int            # how many pauses have happened
    answers: Annotated[list[dict], operator.add]   # [{questions, answer}, ...]

    # Search.
    plan: dict                     # title variants, location, date range, pages
    postings: Annotated[list[dict], merge_postings]  # de-duplicated postings
    relevant_count: int            # drives the second routing decision
    broaden_retries: int           # 0, 1 or 2

    # Analysis (Day 2).
    analysis_set: list[dict]       # relevant, recent postings, each with an "aid"
    extractions: Annotated[list[dict], operator.add]  # what the model read, per batch
    brief: dict                    # the final TalentBrief as a dict

    # Run notes that end up in the final brief.
    assumptions: Annotated[list[str], operator.add]
    notes: Annotated[list[str], operator.add]
