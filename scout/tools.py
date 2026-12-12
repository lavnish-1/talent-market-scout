"""The jobs API exposed to the model as a LangChain tool."""

from __future__ import annotations

from langchain_core.tools import tool

from scout.providers import jooble


@tool
def search_jobs(keywords: str, location: str, page: int = 1) -> dict:
    """Search real job postings.

    Args:
        keywords: a job title or skills, for example "data analyst".
        location: a city, state or country, for example "Bangalore, India".
        page: result page number, starting at 1.

    Returns a dict with "total" (matches reported by the API), "postings"
    (a list of normalised postings) and "error" (None, or a short message).
    """
    try:
        raw = jooble.search_raw(keywords, location, page)
    except jooble.JobsAPIError as exc:
        # Return the failure as data so the graph can carry on gracefully.
        return {"total": 0, "postings": [], "error": str(exc)}

    jobs = raw.get("jobs") or []
    return {
        "total": raw.get("totalCount", len(jobs)),
        "postings": [jooble.normalise(j) for j in jobs if isinstance(j, dict)],
        "error": None,
    }
