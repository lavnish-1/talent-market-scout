"""Offline tests: a fake LLM and a fake jobs API, so no keys or network are needed.

They check the graph's *behaviour*: when it pauses, how it resumes, and when it
broadens the search. Run with:  pytest -q
"""

from __future__ import annotations

import pytest
import requests
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout import config
from scout.graph import build_graph
from scout.providers import jooble
import json

from scout.schemas import (
    BatchExtraction, BriefDraft, ClarityCheck, DraftInsight, DraftRecommendation,
    PostingExtraction, SearchPlan,
)
from scout.state import merge_postings


# ------------------------------------------------------------------ fakes
class _Structured:
    def __init__(self, responses):
        self.responses = responses

    def invoke(self, _messages):
        # Pop scripted answers in order; keep repeating the last one.
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


class _ToolModel:
    def __init__(self, calls):
        self.calls = calls

    def invoke(self, _messages):
        return AIMessage(content="", tool_calls=self.calls)


class _Extractor:
    """Fake 'reader': every posting names SQL; even-numbered ones also name Excel."""

    def __init__(self, fail_times=0, drop=0):
        self.fail_times, self.drop, self.calls = fail_times, drop, []

    def invoke(self, messages):
        postings = json.loads(messages[-1].content)
        self.calls.append(len(postings))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ValueError("malformed output")
        rows = []
        for i, p in enumerate(postings[self.drop:]):
            skills = ["SQL"] + (["Excel"] if i % 2 == 0 else [])
            rows.append(PostingExtraction(id=p["id"], skills=skills))
        rows.append(PostingExtraction(id="not-a-real-id", skills=["Fiction"]))  # must be ignored
        return BatchExtraction(postings=rows)


class _Writer:
    def __init__(self, draft=None, fail=False):
        self.draft, self.fail = draft, fail

    def invoke(self, _messages):
        if self.fail:
            raise ValueError("malformed output")
        return self.draft


def good_draft(**over):
    d = dict(
        summary="Demand centres on SQL and Excel.",
        insights=[DraftInsight(fact_id="skill:sql", statement="SQL is the core skill."),
                  DraftInsight(fact_id="skill:made-up", statement="Invented fact.")],
        recommendations=[DraftRecommendation(action="Screen for SQL.", rationale="It is everywhere.")],
        hiring_outlook="Competitive", outlook_fact_ids=["skill:sql"],
        outlook_rationale="Many postings ask for the same skills.",
    )
    d.update(over)
    return BriefDraft(**d)


class FakeLLM:
    def __init__(self, clarity, plan, tool_calls, extractor=None, writer=None):
        self.clarity, self.plan, self.tool_calls = list(clarity), list(plan), tool_calls
        self.extractor = extractor or _Extractor()
        self.writer = writer or _Writer(good_draft())

    def with_structured_output(self, schema):
        if schema is BatchExtraction:
            return self.extractor
        if schema is BriefDraft:
            return self.writer
        return _Structured(self.clarity if schema is ClarityCheck else self.plan)

    def bind_tools(self, _tools):
        return _ToolModel(self.tool_calls)


def clear(role="Data Analyst", location="Bangalore, India"):
    return ClarityCheck(is_clear=True, questions=[], role=role, location=location)


def unclear(*questions):
    return ClarityCheck(
        is_clear=False, questions=list(questions), role="Engineer", location="Texas"
    )


PLAN = SearchPlan(title_variants=["data analyst", "business analyst"], location="Bangalore, India")
CALLS = [
    {"name": "search_jobs", "args": {"keywords": "data analyst", "location": "Bangalore, India", "page": 1}, "id": "1"},
    {"name": "search_jobs", "args": {"keywords": "business analyst", "location": "Bangalore, India", "page": 1}, "id": "2"},
]


@pytest.fixture()
def fake_api(monkeypatch):
    """A fake Jooble: returns `per_call` unique analyst postings per call."""
    state = {"per_call": 30, "calls": []}

    def search_raw(keywords, location, page=1, use_cache=True):
        state["calls"].append((keywords, location, page))
        n = state["per_call"]
        jobs = [
            {"id": f"{keywords}-{page}-{i}", "title": f"{keywords} {i}", "company": f"Co{i}",
             "location": location, "snippet": "<b>SQL</b> &amp; Excel", "salary": "", "type": "Full-time",
             "updated": state.get("updated", "")}
            for i in range(n)
        ]
        return {"totalCount": n, "jobs": jobs}

    monkeypatch.setattr(jooble, "search_raw", search_raw)
    return state


def run(llm, role="Data Analyst", location="Bangalore"):
    graph = build_graph(llm=llm, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}
    result = graph.invoke({"raw_request": {"role": role, "location": location}}, cfg)
    return graph, cfg, result


# ------------------------------------------------------------------ tests
def test_clear_request_skips_the_pause(fake_api):
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    assert not result.get("__interrupt__")
    assert result["clarify_rounds"] == 0
    assert result["broaden_retries"] == 0  # 60 postings >= threshold
    assert len(result["postings"]) == 60


def test_ambiguous_request_pauses_then_resumes_on_the_same_thread(fake_api):
    llm = FakeLLM(
        [unclear("Which kind of engineer?", "Whole state or one city?"),
         clear("Software Engineer", "Austin, Texas")],
        [PLAN], CALLS,
    )
    graph, cfg, result = run(llm, "Engineer", "Texas")

    # 1) It paused and showed the questions.
    interrupt = result["__interrupt__"][0].value
    assert interrupt["questions"] == ["Which kind of engineer?", "Whole state or one city?"]
    assert not fake_api["calls"]  # nothing fetched before the user answered

    # 2) Resuming with the answer continues from the same point.
    result = graph.invoke(Command(resume="software, Austin"), cfg)
    assert not result.get("__interrupt__")
    assert result["request"]["role"] == "Software Engineer"
    assert result["answers"][0]["answer"] == "software, Austin"
    assert result["clarify_rounds"] == 1
    assert fake_api["calls"]  # fetching happened only after the answer


def test_vague_answers_stop_after_max_rounds_and_record_an_assumption(fake_api):
    llm = FakeLLM([unclear("Which engineer?")], [PLAN], CALLS)  # never becomes clear
    graph, cfg, result = run(llm, "Engineer", "Texas")
    pauses = 0
    while result.get("__interrupt__"):
        pauses += 1
        result = graph.invoke(Command(resume="not sure"), cfg)
    assert pauses == config.MAX_CLARIFY_ROUNDS
    assert result["assumptions"] and "Still unclear" in result["assumptions"][0]
    assert result["postings"]  # it still produced a result


def test_too_few_postings_broadens_at_most_twice_then_continues(fake_api):
    fake_api["per_call"] = 2  # 2 calls x 2 postings: well below the threshold
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    assert result["broaden_retries"] == config.MAX_BROADEN_RETRIES
    assert any("broadening" in n for n in result["notes"])
    assert any("fewer postings than the target" in n for n in result["notes"])
    # 2 title variants x pages 1, 2, 3 across the initial fetch and the 2 retries;
    # the fake model only ever asks for page 1, so the code tops up the rest
    assert len(fake_api["calls"]) == 2 * (1 + 2 + 3)
    assert {c[2] for c in fake_api["calls"]} == {1, 2, 3}


def test_api_failure_is_handled_without_crashing(monkeypatch):
    def boom(*a, **k):
        raise jooble.JobsAPIError("Jooble unavailable after 3 attempts (HTTP 503)")

    monkeypatch.setattr(jooble, "search_raw", boom)
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    assert result["postings"] == []
    assert any("unavailable" in n for n in result["notes"])


def test_model_that_skips_the_tool_falls_back_to_the_plan(fake_api):
    _, _, result = run(FakeLLM([clear()], [PLAN], tool_calls=[]))
    assert fake_api["calls"], "fallback should call the API from the plan"
    assert result["postings"]


def test_merge_postings_removes_duplicates_across_boards():
    a = {"title": "Data Analyst", "company": "Acme", "location": "Bangalore", "link": "x"}
    b = {"title": "data analyst ", "company": "ACME", "location": "bangalore", "link": "y"}
    c = {"title": "Data Analyst", "company": "Beta", "location": "Bangalore", "link": "z"}
    assert len(merge_postings([a], [b, c])) == 2


def test_normalise_cleans_html_and_survives_missing_fields():
    job = jooble.normalise({"title": "<b>Data</b> Analyst", "snippet": "SQL&nbsp;&amp; Excel"})
    assert job["title"] == "Data Analyst"
    assert job["snippet"] == "SQL & Excel"
    assert job["company"] == "" and job["salary_text"] == ""


def test_provider_retries_transient_errors_but_not_client_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("JOOBLE_API_KEY", "secret-key")
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(jooble.time, "sleep", lambda s: None)

    class Resp:
        def __init__(self, code, data=None, content_type="application/json"):
            self.status_code, self._data = code, data or {}
            self.headers = {"content-type": content_type}

        def json(self):
            return self._data

    codes = iter([Resp(503), Resp(429), Resp(200, {"totalCount": 1, "jobs": [{"title": "x"}]})])
    monkeypatch.setattr(requests, "post", lambda *a, **k: next(codes))
    assert jooble.search_raw("x", "y")["totalCount"] == 1

    # an HTML 403 is the bot screen: retried, then reported without the key
    calls = []

    def html_403(*a, **k):
        calls.append(1)
        return Resp(403, content_type="text/html")

    monkeypatch.setattr(requests, "post", html_403)
    with pytest.raises(jooble.JobsAPIError) as err:
        jooble.search_raw("blocked", "place")
    assert len(calls) == config.MAX_ATTEMPTS and "secret-key" not in str(err.value)

    # circuit breaker: the next call does not touch the network at all
    with pytest.raises(jooble.JobsAPIError):
        jooble.search_raw("blocked2", "place")
    assert len(calls) == config.MAX_ATTEMPTS
    monkeypatch.setattr(jooble, "_blocked_until", 0.0)  # reset for the rest of the test

    # a JSON 403 is a real rejection: fail at once, message must not contain the key
    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp(403))
    with pytest.raises(jooble.JobsAPIError) as err:
        jooble.search_raw("other", "place")
    assert "secret-key" not in str(err.value)

    # a timeout error must not leak the URL (which holds the key)
    def timeout(*a, **k):
        raise requests.Timeout("https://jooble.org/api/secret-key timed out")

    monkeypatch.setattr(requests, "post", timeout)
    with pytest.raises(jooble.JobsAPIError) as err:
        jooble.search_raw("third", "place")
    assert "secret-key" not in str(err.value)


# ------------------------------------------------------- Day 2: analysis
def test_brief_numbers_come_from_code_and_bad_citations_are_dropped(fake_api):
    ext = _Extractor()
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, extractor=ext))
    brief = result["brief"]
    assert brief["postings_analysed"] == 60
    sql = next(i for i in brief["insights"] if "SQL" in i["statement"])
    assert (sql["supporting_postings"], sql["out_of"]) == (60, 60)  # counted by code
    assert sql["confidence"] == "High"
    assert len(brief["insights"]) == 1  # the invented fact id was dropped...
    assert any("unknown or repeated fact" in n for n in brief["run_notes"])  # ...and noted
    assert brief["hiring_outlook"] == "Competitive"


def test_extraction_for_unknown_ids_is_ignored(fake_api):
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    facts_text = json.dumps(result["brief"])
    assert "Fiction" not in facts_text


def test_up_to_200_postings_use_one_batch_above_that_many(fake_api):
    ext = _Extractor()
    run(FakeLLM([clear()], [PLAN], CALLS, extractor=ext))  # 60 postings
    assert ext.calls == [60]

    fake_api["per_call"] = 150  # 2 calls x 150 = 300 postings > 200
    ext = _Extractor()
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, extractor=ext))
    assert sorted(ext.calls) == [50] * 6  # six parallel batches of 50
    assert result["brief"]["postings_analysed"] == 300


def test_a_failing_batch_is_retried_then_reported_not_fatal(fake_api):
    ext = _Extractor(fail_times=1)  # first try fails, the retry works
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, extractor=ext))
    assert len(ext.calls) == 2 and result["brief"]["insights"]

    ext = _Extractor(fail_times=99)  # never works
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, extractor=ext))
    notes = " ".join(result["brief"]["run_notes"])
    assert "failed after 2 tries" in notes and "read 0 of 60" in notes
    assert result["brief"]["postings_analysed"] == 60  # still a brief, not a crash


def test_wording_failure_falls_back_to_computed_facts(fake_api):
    llm = FakeLLM([clear()], [PLAN], CALLS, writer=_Writer(fail=True))
    _, _, result = run(llm)
    brief = result["brief"]
    assert brief["hiring_outlook"] is None
    assert brief["insights"] and brief["insights"][0]["supporting_postings"] > 0
    assert any("wording" in n.lower() for n in brief["run_notes"])


def test_no_postings_gives_an_honest_brief_without_calling_the_writer(monkeypatch):
    def boom(*a, **k):
        raise jooble.JobsAPIError("Jooble unavailable after 3 attempts (HTTP 403)")

    monkeypatch.setattr(jooble, "search_raw", boom)
    writer = _Writer(fail=True)  # would raise if it were called
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, writer=writer))
    brief = result["brief"]
    assert brief["postings_analysed"] == 0 and brief["hiring_outlook"] is None
    assert "too few" in brief["summary"]
    assert any("unavailable" in n for n in brief["run_notes"])


def test_old_postings_are_filtered_by_the_plan_window(fake_api, monkeypatch):
    from scout import analysis

    monkeypatch.setattr(analysis, "today", lambda: __import__("datetime").date(2026, 12, 12))
    fake_api["updated"] = "2026-06-01T00:00:00"  # ~194 days old: outside 30, 60 and 120
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    assert result["relevant_count"] == 0
    assert result["broaden_retries"] == config.MAX_BROADEN_RETRIES  # tried to widen
    assert result["brief"]["postings_analysed"] == 0
    assert any("older than" in n for n in result["brief"]["run_notes"])


def test_pay_parsing_and_median_rules():
    from scout import analysis as a

    assert a.parse_salary("Rs 3 - 6 lakhs p.a.")["mid"] == 450_000
    assert a.parse_salary("$50 - $70 per hour")["period"] == "hour"
    assert a.parse_salary("Competitive") is None
    two = [{"salary_text": "Rs 3 - 6 lakhs p.a."}, {"salary_text": "Rs 0.5 - 5 lakhs p.a."}, {"salary_text": ""}]
    s = a.pay_summary(two)
    assert (s["disclosed"], s["parsed"], s["median"]) == (2, 2, None)  # 2 < 3: no median
    three = two[:2] + [{"salary_text": "Rs 4 - 8 lakhs p.a."}]
    assert a.pay_summary(three)["median"]["n"] == 3


def test_confidence_rules_and_small_sample_cap():
    from scout import analysis as a

    assert a.confidence(30, 60) == "High"
    assert a.confidence(8, 15) == "Medium"  # 53% share but a small sample: capped
    assert a.confidence(4, 20) == "Medium"
    assert a.confidence(2, 60) == "Low"
    assert a.confidence(0, 60) == "Low"


def test_recency_and_number_audit_helpers():
    import datetime as dt

    from scout import analysis as a

    now = dt.date(2026, 12, 12)
    assert a.is_recent({"updated": "2026-12-01T00:00:00"}, 30, now)
    assert not a.is_recent({"updated": "2026-09-17T08:12:44.9577118+00:00"}, 30, now)
    assert a.is_recent({"updated": ""}, 30, now)  # undated passes, and is counted in notes
    facts = {"skill:sql": {"label": "x", "count": 20, "of": 30, "percent": 67}}
    assert a.unverified_numbers("SQL appears in 20 of 30 postings (67%)", facts, set()) == []
    assert a.unverified_numbers("Salaries rose 45%", facts, set()) == ["45"]


# ------------------------------------------------ review fixes (real run)
def test_calls_the_model_skipped_are_topped_up_from_the_plan(fake_api):
    one_call = CALLS[:1]  # the model only searches the first title, page 1
    _, _, result = run(FakeLLM([clear()], [PLAN], one_call))
    searched = {(k, p) for k, _, p in fake_api["calls"]}
    assert ("business analyst", 1) in searched  # added by the code, from the plan
    assert result["relevant_count"] >= config.MIN_RELEVANT_POSTINGS


def test_outlook_confidence_is_computed_and_bad_citations_are_noted(fake_api):
    from scout import analysis as a

    assert a.outlook_confidence(60, ["High", "Low"]) == "High"
    assert a.outlook_confidence(10, ["High"]) == "Medium"   # thin sample steps it down
    assert a.outlook_confidence(10, ["Low"]) == "Low"
    assert a.outlook_confidence(60, []) == "Low"

    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    brief = result["brief"]
    assert brief["outlook_confidence"] == "High"  # cites skill:sql, 60 of 60 postings

    bad = good_draft(outlook_fact_ids=["skill:made-up"])
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, writer=_Writer(bad)))
    assert result["brief"]["outlook_confidence"] == "Low"
    assert any("cited no computed fact" in n for n in result["brief"]["run_notes"])


def test_brief_states_the_snippet_coverage_limit(fake_api):
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    assert any(n.startswith("Coverage:") and "lower bounds" in n for n in result["brief"]["run_notes"])


def test_repeated_cooling_down_errors_are_reported_once(monkeypatch):
    calls = []

    def blocked(*a, **k):
        calls.append(1)
        raise jooble.JobsAPIError("Jooble skipped: bot screen seen moments ago (cooling down)")

    monkeypatch.setattr(jooble, "search_raw", blocked)
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))
    notes = [n for n in result["brief"]["run_notes"] if "cooling down" in n]
    assert len(calls) > 3 and len(notes) == config.MAX_BROADEN_RETRIES + 1  # one line per fetch round


def test_date_window_in_the_summary_is_not_flagged_as_an_unverified_number(fake_api):
    # 45 is deliberately not equal to any computed count, so only the scope allowance can excuse it
    draft = good_draft(summary="Based on 60 postings over a 45 day window, SQL leads.")
    plan45 = SearchPlan(title_variants=["data analyst", "business analyst"],
                        location="Bangalore, India", max_age_days=45)
    _, _, result = run(FakeLLM([clear()], [plan45], CALLS, writer=_Writer(draft)))
    assert not any("do not match any computed fact" in n for n in result["brief"]["run_notes"])


class _CapturingWriter(_Writer):
    """Remembers what the brief writer was shown."""

    def invoke(self, messages):
        self.seen = json.loads(messages[-1].content)
        return super().invoke(messages)


def test_facts_backed_by_fewer_than_three_postings_are_not_offered(fake_api):
    # In the fake data each employer 'Co<i>' appears in exactly 2 postings: trivia, not an insight.
    draft = good_draft(insights=[DraftInsight(fact_id="skill:sql", statement="SQL leads."),
                                 DraftInsight(fact_id="company:co0", statement="Co0 hires.")])
    writer = _CapturingWriter(draft)
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, writer=writer))
    offered = writer.seen["facts"]
    assert "skill:sql" in offered and not any(f.startswith("company:") for f in offered)
    brief = result["brief"]
    assert [i["statement"] for i in brief["insights"]] == ["SQL leads."]  # the thin one was dropped
    assert any("fewer than 3 postings were not used" in n for n in brief["run_notes"])


def test_outlook_cannot_rest_on_employment_type_or_pay_facts(fake_api):
    draft = good_draft(outlook_fact_ids=["type:full-time"], outlook_rationale="Most roles are full-time.")
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS, writer=_Writer(draft)))
    brief = result["brief"]
    assert any("employment-type or pay facts were ignored" in n for n in brief["run_notes"])
    assert brief["outlook_confidence"] == "Low"  # nothing legitimate left to cite


def test_outlook_citing_a_skill_fact_is_kept(fake_api):
    _, _, result = run(FakeLLM([clear()], [PLAN], CALLS))  # good_draft cites skill:sql
    assert not any("were ignored" in n for n in result["brief"]["run_notes"])
    assert result["brief"]["outlook_confidence"] == "High"
