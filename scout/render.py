"""Turn a TalentBrief dict into readable text (terminal and samples/*.md)."""

from __future__ import annotations


def to_markdown(brief: dict) -> str:
    req = brief.get("request", {})
    lines = [f"# Talent market brief: {req.get('role', '?')}, {req.get('location', '?')}", ""]
    conf = brief.get("outlook_confidence")
    lines += [f"**Hiring outlook:** {brief.get('hiring_outlook') or 'not rated'}"
              + (f" (confidence: {conf})" if conf and brief.get("hiring_outlook") else ""),
              f"_{brief.get('outlook_rationale', '')}_", ""]
    lines += ["## Summary", brief.get("summary", ""), ""]
    lines += ["## Insights"]
    for i in brief.get("insights", []):
        lines.append(f"- **[{i['confidence']}]** {i['statement']}  "
                     f"({i['supporting_postings']} of {i['out_of']} postings)")
    lines += ["", "## Recommendations"]
    for r in brief.get("recommendations", []):
        lines.append(f"- **{r['action']}** {r['rationale']}")
    lines += ["", "## Run notes",
              f"- Postings fetched: {brief.get('postings_fetched')}; analysed: {brief.get('postings_analysed')}"]
    lines += [f"- {n}" for n in brief.get("run_notes", [])]
    return "\n".join(lines) + "\n"
