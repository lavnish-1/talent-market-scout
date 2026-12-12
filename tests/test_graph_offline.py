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
from scout.schemas import ClarityCheck, SearchPlan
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


class FakeLLM:
    def __init__(self, clarity, plan, tool_calls):
        self.clarity, self.plan, self.tool_calls = list(clarity), list(plan), tool_calls

    def with_structured_output(self, schema):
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
             "location": location, "snippet": "<b>SQL</b> &amp; Excel", "salary": ""}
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
    assert "fewer postings than the target" in result["notes"][-1]
    # initial fetch + 2 retries, 2 tool calls each
    assert len(fake_api["calls"]) == 3 * len(CALLS)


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
