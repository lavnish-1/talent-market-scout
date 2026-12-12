"""The Talent Market Scout graph (Day 1: intake -> clarify -> plan -> fetch).

    START -> intake -> check_clarity --(unclear)--> ask_user --+
                           |  ^------------------------------+  (loop, capped)
                           +--(clear)--> plan_search -> fetch_postings
                                                          |
                                   (too few, retries left) +--> broaden --+
                                                          |               |
                                                          |<--------------+
                                   (enough, or retries used up)
                                                          +--> analyse_placeholder -> END

Routing decisions live in conditional edges (route_after_clarity and
route_after_fetch), not inside nodes, so they are visible in the graph.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from scout import config
from scout.schemas import ClarityCheck, SearchPlan
from scout.state import ScoutState
from scout.tools import search_jobs

CLARITY_SYSTEM = """You help a recruiting analyst prepare a talent market brief.
Decide whether the hiring request is specific enough to search real job postings.

A request is UNCLEAR when a reasonable reader could mean very different jobs or
places, for example "Engineer" (software, civil or mechanical?) or "Texas" (the
whole state or one city?). If it is unclear, set is_clear=false and ask 1-3 short,
targeted questions. Only ask about things that change the search.

Rules:
- If the user has already answered a question, do not ask it again.
- If an answer was vague, ask at most one narrower follow-up, or accept a sensible default.
- If the request is clear, set is_clear=true and return no questions.
- Always return your best normalised role, location, seniority, work_mode and
  currency, using any answers given (use null when unknown)."""

PLAN_SYSTEM = """You plan a job-postings search. Given a clarified hiring request,
return 2-4 title variants employers actually use (most common first), a location
string suitable for a job search API, and sensible search settings."""

FETCH_SYSTEM = """You gather job postings with the search_jobs tool.
Call search_jobs once for each title variant in the plan, using the plan's
location, and read pages 1..plan.pages for each. Do not invent results."""

_STOPWORDS = {"and", "the", "for", "with", "senior", "junior", "lead", "sr", "jr", "intern"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#]+", (text or "").lower()) if len(t) > 2}


def is_relevant(posting: dict, plan: dict) -> bool:
    """Cheap relevance test: the title shares a meaningful word with a title variant.

    Deliberately simple and deterministic. Known weakness: very generic words
    such as "engineer" match many unrelated jobs (listed in the write-up).
    """
    wanted = set()
    for variant in plan.get("title_variants", []):
        wanted |= _tokens(variant) - _STOPWORDS
    return bool(wanted & _tokens(posting.get("title", "")))


def build_graph(llm=None, checkpointer=None):
    """Build and compile the graph. `llm` and `checkpointer` are injectable for tests."""
    if llm is None:
        from scout.llm import get_llm

        llm = get_llm()
    if checkpointer is None:
        checkpointer = MemorySaver()

    # ----------------------------------------------------------------- nodes
    def intake(state: ScoutState) -> dict:
        raw = state.get("raw_request") or state.get("request") or {}
        role = str(raw.get("role", "")).strip()
        location = str(raw.get("location", "")).strip()
        cleaned = {**raw, "role": role, "location": location}
        return {
            "raw_request": cleaned,
            "request": cleaned,
            "clarify_rounds": 0,
            "broaden_retries": 0,
            "needs_clarification": False,
        }

    def check_clarity(state: ScoutState) -> dict:
        history = [
            {"questions": a["questions"], "answer": a["answer"]}
            for a in state.get("answers", [])
        ]
        payload = {"request": state["raw_request"], "questions_and_answers_so_far": history}
        check: ClarityCheck = llm.with_structured_output(ClarityCheck).invoke(
            [SystemMessage(CLARITY_SYSTEM), HumanMessage(json.dumps(payload))]
        )
        request = {
            "role": check.role,
            "location": check.location,
            "seniority": check.seniority,
            "work_mode": check.work_mode,
            "currency": check.currency,
        }
        questions = [q.strip() for q in check.questions if q.strip()][:3]
        rounds = state.get("clarify_rounds", 0)
        wants_to_ask = (not check.is_clear) and bool(questions)

        update: dict = {"request": request, "questions": questions}
        if wants_to_ask and rounds >= config.MAX_CLARIFY_ROUNDS:
            # The user has had their chances: stop asking and say what we assumed.
            update["needs_clarification"] = False
            update["assumptions"] = [
                f"Still unclear after {rounds} question round(s); proceeded with "
                f"role='{request['role']}', location='{request['location']}'."
            ]
        else:
            update["needs_clarification"] = wants_to_ask
        return update

    def ask_user(state: ScoutState) -> dict:
        # interrupt() pauses the run and hands this payload to the caller.
        # On resume this node re-runs from its top and interrupt() returns the
        # answer, so nothing with side effects may come before it.
        answer = interrupt(
            {"questions": state["questions"], "round": state.get("clarify_rounds", 0) + 1}
        )
        return {
            "answers": [{"questions": state["questions"], "answer": str(answer).strip()}],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        }

    def plan_search(state: ScoutState) -> dict:
        plan: SearchPlan = llm.with_structured_output(SearchPlan).invoke(
            [SystemMessage(PLAN_SYSTEM), HumanMessage(json.dumps(state["request"]))]
        )
        variants = [v.strip() for v in plan.title_variants if v.strip()][:4]
        if not variants:  # never plan an empty search
            variants = [state["request"]["role"]]
        return {
            "plan": {
                "title_variants": variants,
                "location": plan.location or state["request"]["location"],
                "max_age_days": max(1, plan.max_age_days),
                "target_postings": max(1, plan.target_postings),
                "pages": max(1, min(plan.pages, 3)),
            }
        }

    def fetch_postings(state: ScoutState) -> dict:
        plan = state["plan"]
        model = llm.bind_tools([search_jobs])
        ai = model.invoke([SystemMessage(FETCH_SYSTEM), HumanMessage(json.dumps(plan))])
        calls = list(getattr(ai, "tool_calls", None) or [])

        if not calls:
            # The model skipped the tool: fall back to the plan so the run still works.
            calls = [
                {"name": "search_jobs", "args": {"keywords": v, "location": plan["location"], "page": p}}
                for v in plan["title_variants"]
                for p in range(1, plan["pages"] + 1)
            ]
        calls = calls[: config.MAX_TOOL_CALLS_PER_FETCH]

        new_postings: list[dict] = []
        notes: list[str] = []
        for call in calls:
            args = call.get("args", {})
            try:
                result = search_jobs.invoke(args)
            except Exception as exc:  # bad arguments from the model, etc.
                notes.append(f"search_jobs({args}) failed: {type(exc).__name__}")
                continue
            if result.get("error"):
                notes.append(f"search_jobs({args}) error: {result['error']}")
            else:
                notes.append(f"search_jobs({args}) -> {len(result['postings'])} postings")
            new_postings.extend(result.get("postings", []))

        return {"postings": new_postings, "notes": notes}

    def count_relevant(state: ScoutState) -> dict:
        plan = state["plan"]
        n = sum(1 for p in state.get("postings", []) if is_relevant(p, plan))
        return {"relevant_count": n}

    def broaden(state: ScoutState) -> dict:
        """Deterministic widening, so retries are predictable and explainable."""
        retries = state.get("broaden_retries", 0) + 1
        plan = dict(state["plan"])
        plan["max_age_days"] = plan["max_age_days"] * 2
        plan["pages"] = min(plan["pages"] + 1, 3)
        if retries == 2 and "," in plan["location"]:
            # Second retry: widen the place, e.g. "Austin, Texas" -> "Texas".
            plan["location"] = plan["location"].split(",")[-1].strip()
        return {
            "plan": plan,
            "broaden_retries": retries,
            "notes": [
                f"Only {state.get('relevant_count', 0)} relevant postings; broadening "
                f"(retry {retries}/{config.MAX_BROADEN_RETRIES}): date range "
                f"{plan['max_age_days']} days, pages {plan['pages']}, location '{plan['location']}'."
            ],
        }

    def analyse_placeholder(state: ScoutState) -> dict:
        # Day 2 replaces this with batched analysis and the structured brief.
        note = f"Fetched {len(state.get('postings', []))} unique postings; analysis not built yet."
        if state.get("relevant_count", 0) < config.MIN_RELEVANT_POSTINGS:
            note += " Continuing with fewer postings than the target after broadening."
        return {"notes": [note]}

    # --------------------------------------------------------------- routing
    def route_after_clarity(state: ScoutState) -> str:
        return "ask_user" if state.get("needs_clarification") else "plan_search"

    def route_after_fetch(state: ScoutState) -> str:
        enough = state.get("relevant_count", 0) >= config.MIN_RELEVANT_POSTINGS
        out_of_retries = state.get("broaden_retries", 0) >= config.MAX_BROADEN_RETRIES
        return "analyse_placeholder" if (enough or out_of_retries) else "broaden"

    # ----------------------------------------------------------------- graph
    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("check_clarity", check_clarity)
    g.add_node("ask_user", ask_user)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("count_relevant", count_relevant)
    g.add_node("broaden", broaden)
    g.add_node("analyse_placeholder", analyse_placeholder)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges(
        "check_clarity", route_after_clarity, {"ask_user": "ask_user", "plan_search": "plan_search"}
    )
    g.add_edge("ask_user", "check_clarity")  # re-check with the new answers
    g.add_edge("plan_search", "fetch_postings")
    g.add_edge("fetch_postings", "count_relevant")
    g.add_conditional_edges(
        "count_relevant",
        route_after_fetch,
        {"broaden": "broaden", "analyse_placeholder": "analyse_placeholder"},
    )
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_placeholder", END)

    return g.compile(checkpointer=checkpointer)
