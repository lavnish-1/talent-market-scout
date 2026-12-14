"""The Talent Market Scout graph.

    START -> intake -> check_clarity --(unclear)--> ask_user --+
                           |  ^------------------------------+  (loop, capped)
                           +--(clear)--> plan_search -> fetch_postings -> count_relevant
                                                          ^                    |
                                   (too few, retries left)|                    |
                                              broaden <---+--------------------+
                                   (enough, or retries used up)                |
                                                                               v
                       prepare_analysis --Send per batch--> extract_batch (parallel)
                              |                                      |
                              +------(nothing to analyse)-----> write_brief <-+
                                                                     |
                                                                    END

Routing decisions live in conditional edges (route_after_clarity and
route_after_fetch), not inside nodes, so they are visible in the graph.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from scout import analysis, config
from scout.schemas import (
    BatchExtraction,
    BriefDraft,
    ClarityCheck,
    Insight,
    Recommendation,
    SearchPlan,
    TalentBrief,
)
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

EXTRACT_SYSTEM = """You read job postings for a recruiting analyst. For EACH posting
return its id and what its TEXT says: up to 8 concrete skills, tools or technologies
named in the title or snippet, seniority only if the title states it, and work mode
only if the text states it. Never guess or add skills the text does not mention.
Return every id you were given exactly once."""

BRIEF_SYSTEM = """You write a talent market brief for a hiring manager from a FACTS TABLE
computed from real job postings. Rules:
- Use only facts in the table. Each insight must copy one fact_id exactly.
- Do not state any number yourself, except by quoting a figure that appears in the
  table. The system attaches the counts and confidence to each insight.
- Postings are only one signal (no candidate-supply data): keep claims modest.
- Begin the summary with the scope: how many postings were analysed and the date window
  (quote them from "scope"). Say plainly what the postings can and cannot tell us.
- Prefer insights a hiring manager can act on (skills demanded, seniority, work mode,
  employer concentration). Do not report trivia.
- Pick the hiring outlook from the facts only: Favourable, Competitive or Hard to fill,
  and list the 1-3 fact ids it rests on. Base it on skills, seniority, work mode or employer
  facts. Employment type ('type:') and pay disclosure ('pay:') say little about how hard a
  role is to fill, so do not cite them for the outlook. If the facts are thin, say so in the rationale;
  never justify an outlook by pointing at missing data. When every cited fact is thin, say
  "the evidence is too thin to be sure" and use Competitive as the neutral choice.
- When you state a share, use the count and out_of figures from the table."""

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
        # The model chooses the calls, but the PLAN decides what must be covered:
        # add any (title, page) the model skipped, so broadening really widens the search.
        def _key(args):
            return (str(args.get("keywords", "")).strip().lower(), int(args.get("page", 1) or 1))

        covered = {_key(c.get("args", {})) for c in calls}
        for v in plan["title_variants"]:
            for pg in range(1, plan["pages"] + 1):
                if (v.strip().lower(), pg) not in covered:
                    calls.append({"name": "search_jobs",
                                  "args": {"keywords": v, "location": plan["location"], "page": pg}})
        calls = calls[: config.MAX_TOOL_CALLS_PER_FETCH]

        new_postings: list[dict] = []
        notes: list[str] = []
        skipped = 0
        for call in calls:
            args = call.get("args", {})
            try:
                result = search_jobs.invoke(args)
            except Exception as exc:  # bad arguments from the model, etc.
                notes.append(f"Search with arguments {args} failed: {type(exc).__name__}")
                continue
            what = f"Search '{args.get('keywords')}' in '{args.get('location')}' page {args.get('page', 1)}"
            if result.get("error") and "cooling down" in result["error"]:
                skipped += 1  # reported once below, not once per call
            elif result.get("error"):
                notes.append(f"{what}: {result['error']}")
            else:
                notes.append(f"{what}: {len(result['postings'])} postings")
            new_postings.extend(result.get("postings", []))

        if skipped:
            notes.append(f"{skipped} further search(es) skipped: Jooble's bot screen was seen moments ago (cooling down).")
        return {"postings": new_postings, "notes": notes}

    def count_relevant(state: ScoutState) -> dict:
        plan = state["plan"]
        n = sum(
            1
            for p in state.get("postings", [])
            if is_relevant(p, plan) and analysis.is_recent(p, plan["max_age_days"])
        )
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

    def prepare_analysis(state: ScoutState) -> dict:
        """Keep relevant, recent postings; give each a stable id; cap the volume."""
        plan = state["plan"]
        fetched = state.get("postings", [])
        relevant = [p for p in fetched if is_relevant(p, plan)]
        recent = [p for p in relevant if analysis.is_recent(p, plan["max_age_days"])]
        notes = [
            f"{len(fetched)} unique postings fetched; {len(fetched) - len(relevant)} dropped as "
            f"not matching the searched titles; {len(relevant) - len(recent)} dropped as older than "
            f"{plan['max_age_days']} days; {len(recent)} kept."
        ]
        undated = sum(1 for p in recent if analysis.age_in_days(p) is None)
        if undated:
            notes.append(f"{undated} kept postings carry no date, so recency could not be checked.")
        if state.get("relevant_count", 0) < config.MIN_RELEVANT_POSTINGS:
            notes.append("Continuing with fewer postings than the target after broadening.")

        # Newest first, so any cap keeps the freshest evidence.
        recent = sorted(recent, key=lambda p: analysis.age_in_days(p) if analysis.age_in_days(p) is not None else 10**6)
        if len(recent) > config.MAX_ANALYSED:
            notes.append(f"Capped analysis at the {config.MAX_ANALYSED} newest of {len(recent)} postings.")
            recent = recent[: config.MAX_ANALYSED]
        return {"analysis_set": [{**p, "aid": f"p{i}"} for i, p in enumerate(recent)], "notes": notes}

    def extract_batch(payload: dict) -> dict:
        """Map step: the model READS one batch of postings. Runs in parallel via Send."""
        batch = payload["batch"]
        compact = [
            {"id": p["aid"], "title": p.get("title", ""), "snippet": (p.get("snippet") or "")[:400]}
            for p in batch
        ]
        label = f"batch {payload['batch_no']}/{payload['of']}"
        last_error = "unknown"
        for attempt in (1, 2):  # one retry for malformed or failed output
            try:
                out: BatchExtraction = llm.with_structured_output(BatchExtraction).invoke(
                    [SystemMessage(EXTRACT_SYSTEM), HumanMessage(json.dumps(compact))]
                )
                items = [e.model_dump() for e in out.postings]
                return {"extractions": items, "notes": []}
            except Exception as exc:
                last_error = type(exc).__name__
        return {"extractions": [], "notes": [f"Analysis {label} failed after 2 tries ({last_error}); its postings are counted as unread."]}

    def write_brief(state: ScoutState) -> dict:
        postings = state.get("analysis_set", [])
        extracted = analysis.clean_extractions(
            state.get("extractions", []), {p["aid"] for p in postings}
        )
        notes: list[str] = []
        if postings and len(extracted) < len(postings):
            notes.append(f"The model read {len(extracted)} of {len(postings)} postings; skill figures use the {len(extracted)} read.")
        all_facts = analysis.build_facts(postings, extracted)
        # Only well-supported facts go to the writer. Pay disclosure is kept even when
        # small, because "almost nobody states pay" is itself the finding.
        facts = {fid: f for fid, f in all_facts.items()
                 if f["count"] >= config.MIN_FACT_POSTINGS or fid == "pay:disclosed"}
        if not facts:
            facts = all_facts
        elif len(facts) < len(all_facts):
            notes.append(f"{len(all_facts) - len(facts)} computed fact(s) backed by fewer than "
                         f"{config.MIN_FACT_POSTINGS} postings were not used as insights.")

        draft: BriefDraft | None = None
        if len(postings) >= config.MIN_TO_ANALYSE and facts:
            table = {fid: {"label": f["label"], "count": f["count"], "out_of": f["of"]} for fid, f in facts.items()}
            scope = {"postings_analysed": len(postings), "postings_fetched": len(state.get("postings", [])),
                     "date_window_days": state["plan"]["max_age_days"]}
            payload = {"request": state.get("request", {}), "scope": scope, "facts": table}
            for attempt in (1, 2):
                try:
                    draft = llm.with_structured_output(BriefDraft).invoke(
                        [SystemMessage(BRIEF_SYSTEM), HumanMessage(json.dumps(payload))]
                    )
                    break
                except Exception as exc:
                    notes.append(f"Brief wording attempt {attempt} failed ({type(exc).__name__}).")

        brief = _assemble_brief(state, postings, facts, draft, notes, extracted)
        return {"brief": brief.model_dump()}

    def _assemble_brief(state, postings, facts, draft, notes, extracted) -> TalentBrief:
        total = len(postings)
        insights: list[Insight] = []
        if draft is not None:
            seen = set()
            for d in draft.insights:
                f = facts.get(d.fact_id)
                if f is None or d.fact_id in seen:
                    notes.append(f"Dropped an insight that cited an unknown or repeated fact ('{d.fact_id}').")
                    continue
                seen.add(d.fact_id)
                insights.append(Insight(statement=d.statement.strip(), confidence=f["confidence"],
                                        supporting_postings=f["count"], out_of=f["of"]))
            insights = insights[:6]

        if draft is None or not insights:
            # Deterministic fallback so a model failure still yields a usable brief.
            ranked = sorted(facts.items(), key=lambda kv: -kv[1]["count"])[:5]
            insights = [Insight(statement=f["label"], confidence=f["confidence"],
                                supporting_postings=f["count"], out_of=f["of"]) for _, f in ranked]
            if total >= config.MIN_TO_ANALYSE:
                notes.append("The model's wording was unavailable; insights show the computed facts directly.")

        outlook_conf = None
        if total < config.MIN_TO_ANALYSE:
            summary = (f"Only {total} usable postings were found, too few for reliable conclusions. "
                       "See the run notes for what was tried.")
            outlook, why, recs = None, "Not enough postings to judge.", []
        elif draft is None:
            summary = f"Analysed {total} postings. Wording step unavailable; see the facts below."
            outlook, why, recs = None, "Not available (wording step failed).", []
        else:
            summary, outlook, why = draft.summary.strip(), draft.hiring_outlook, draft.outlook_rationale.strip()
            cited = [f for f in dict.fromkeys(draft.outlook_fact_ids) if f in facts]
            if len(cited) < len(set(draft.outlook_fact_ids)):
                notes.append("Dropped outlook citations of unknown facts.")
            weak = [f for f in cited if f.startswith(("type:", "pay:"))]
            if weak:
                cited = [f for f in cited if f not in weak]
                notes.append("Outlook citations of employment-type or pay facts were ignored: "
                             "they do not show how hard a role is to fill.")
            outlook_conf = analysis.outlook_confidence(total, [facts[f]["confidence"] for f in cited])
            if not cited:
                notes.append("The outlook cited no computed fact, so its confidence is Low.")
            recs = [Recommendation(action=r.action.strip(), rationale=r.rationale.strip())
                    for r in draft.recommendations[:4]]
            prose = " ".join([summary, why] + [i.statement for i in insights]
                             + [r.action + " " + r.rationale for r in recs])
            odd = analysis.unverified_numbers(
                prose, facts, {total, len(state.get("postings", [])), state["plan"]["max_age_days"]}
            )
            if odd:
                notes.append("Figures in the prose that do not match any computed fact (check them): "
                             + ", ".join(sorted(set(odd))))
            notes.append("Outlook is judged from posting volume and requirements only; no candidate-supply data was available.")
            notes.append(analysis.coverage_note(postings, extracted))

        from scout.providers import jooble

        if jooble.STATS["live"] or jooble.STATS["cache"]:
            notes.append(
                f"Data source: {jooble.STATS['live']} search call(s) answered live by Jooble, "
                f"{jooble.STATS['cache']} replayed from the local cache of earlier real responses."
            )
        run_notes = list(state.get("notes", [])) + notes + [f"Assumption: {a}" for a in state.get("assumptions", [])]
        return TalentBrief(
            request=state.get("request", {}), summary=summary, insights=insights, recommendations=recs,
            hiring_outlook=outlook, outlook_confidence=outlook_conf if outlook else None, outlook_rationale=why,
            postings_fetched=len(state.get("postings", [])), postings_analysed=total, run_notes=run_notes,
        )

    # --------------------------------------------------------------- routing
    def route_after_clarity(state: ScoutState) -> str:
        return "ask_user" if state.get("needs_clarification") else "plan_search"

    def route_after_fetch(state: ScoutState) -> str:
        enough = state.get("relevant_count", 0) >= config.MIN_RELEVANT_POSTINGS
        out_of_retries = state.get("broaden_retries", 0) >= config.MAX_BROADEN_RETRIES
        return "prepare_analysis" if (enough or out_of_retries) else "broaden"

    def route_to_batches(state: ScoutState):
        """Fan out one extract_batch per batch (map step); or skip straight to the brief."""
        items = state.get("analysis_set", [])
        if not items:
            return "write_brief"
        # At most BATCH_THRESHOLD postings go in one call; above that, split.
        size = len(items) if len(items) <= config.BATCH_THRESHOLD else config.BATCH_SIZE
        batches = [items[i : i + size] for i in range(0, len(items), size)]
        return [
            Send("extract_batch", {"batch": b, "batch_no": n, "of": len(batches)})
            for n, b in enumerate(batches, 1)
        ]

    # ----------------------------------------------------------------- graph
    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("check_clarity", check_clarity)
    g.add_node("ask_user", ask_user)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("count_relevant", count_relevant)
    g.add_node("broaden", broaden)
    g.add_node("prepare_analysis", prepare_analysis)
    g.add_node("extract_batch", extract_batch)
    g.add_node("write_brief", write_brief)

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
        {"broaden": "broaden", "prepare_analysis": "prepare_analysis"},
    )
    g.add_edge("broaden", "fetch_postings")
    g.add_conditional_edges("prepare_analysis", route_to_batches, ["extract_batch", "write_brief"])
    g.add_edge("extract_batch", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer)
