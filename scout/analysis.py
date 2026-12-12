"""Everything numeric lives here, in plain code. No LLM touches a number.

The model's only jobs are to READ text (which skills does this posting name?)
and to WORD findings. Counting, percentages, pay statistics and confidence
tags are computed here, so every figure in the brief traces back to postings.
"""

from __future__ import annotations

import datetime as dt
import re
import statistics
from collections import Counter

from scout import config

# ----------------------------------------------------------------- dates
def today() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def parse_date(value) -> dt.date | None:
    """Jooble sends ISO strings such as 2026-12-08T00:00:00.0000000. Be forgiving."""
    text = str(value or "").strip()[:10]
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def age_in_days(posting: dict, now: dt.date | None = None) -> int | None:
    d = parse_date(posting.get("updated"))
    return None if d is None else ((now or today()) - d).days


def is_recent(posting: dict, max_age_days: int, now: dt.date | None = None) -> bool:
    """True if the posting is within the window. Undated postings pass: we cannot
    prove they are old, and each run's notes say how many were undated."""
    age = age_in_days(posting, now)
    return True if age is None else age <= max_age_days


# ------------------------------------------------------------------ pay
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def parse_salary(text: str) -> dict | None:
    """Best-effort read of free-text pay such as 'Rs 3 - 6 lakhs p.a.' or '$50-$70 per hour'.

    Returns {"currency", "period", "low", "high", "mid"} or None. Only amounts we
    can interpret are used; everything else stays 'disclosed but not parsed'.
    """
    t = (text or "").lower()
    nums = [float(n.replace(",", "")) for n in _NUM.findall(t)]
    nums = [n for n in nums if n > 0]
    if not nums:
        return None

    if "lakh" in t or "lpa" in t or "rs" in t.split() or "₹" in t or "inr" in t:
        currency = "INR"
    elif "$" in t or "usd" in t:
        currency = "USD"
    elif "£" in t or "gbp" in t:
        currency = "GBP"
    elif "€" in t or "eur" in t:
        currency = "EUR"
    else:
        return None

    scale = 1.0
    if "lakh" in t or "lpa" in t:
        scale = 100_000.0
    elif re.search(r"\d\s*k\b", t):
        scale = 1_000.0
    low, high = min(nums[:2]) * scale, max(nums[:2]) * scale

    if "hour" in t or "/hr" in t or " hr" in t:
        period = "hour"
    elif "month" in t or "/mo" in t:
        period = "month"
    elif "year" in t or "annum" in t or "p.a" in t or "lakh" in t or "lpa" in t or "annual" in t:
        period = "year"
    else:
        return None
    return {"currency": currency, "period": period, "low": low, "high": high, "mid": (low + high) / 2}


def pay_summary(postings: list[dict]) -> dict:
    """Share of postings that disclose pay, plus a median where enough are parseable."""
    total = len(postings)
    disclosed = [p for p in postings if (p.get("salary_text") or "").strip()]
    groups: dict[tuple, list[dict]] = {}
    for p in disclosed:
        parsed = parse_salary(p["salary_text"])
        if parsed:
            groups.setdefault((parsed["currency"], parsed["period"]), []).append(parsed)

    out = {"total": total, "disclosed": len(disclosed), "parsed": sum(len(v) for v in groups.values()),
           "median": None}
    if groups:
        (currency, period), items = max(groups.items(), key=lambda kv: len(kv[1]))
        if len(items) >= config.MIN_PAY_SAMPLES:  # a median of 1-2 numbers would mislead
            mids = [i["mid"] for i in items]
            out["median"] = {
                "currency": currency, "period": period, "n": len(items),
                "median_mid": statistics.median(mids),
                "min_low": min(i["low"] for i in items), "max_high": max(i["high"] for i in items),
            }
    return out


# --------------------------------------------------------------- skills
_ALIASES = {
    "powerbi": "power bi", "microsoft power bi": "power bi", "ms excel": "excel",
    "microsoft excel": "excel", "advanced excel": "excel", "postgres": "postgresql",
    "py": "python", "tableau desktop": "tableau",
    "ml": "machine learning", "gen ai": "generative ai", "genai": "generative ai",
}


def normalise_skill(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip().lower().strip(".,;:()[]"))
    s = _ALIASES.get(s, s)
    return s if 1 < len(s) <= 40 else ""


def clean_extractions(extractions: list[dict], valid_ids: set[str]) -> dict[str, dict]:
    """Keep only extractions for postings we really sent; de-duplicate skills per posting."""
    out: dict[str, dict] = {}
    for e in extractions:
        pid = str(e.get("id", ""))
        if pid not in valid_ids or pid in out:
            continue
        skills = []
        for raw in e.get("skills", [])[:12]:
            s = normalise_skill(raw)
            if s and s not in skills:
                skills.append(s)
        out[pid] = {
            "skills": skills,
            "seniority": (e.get("seniority") or "").strip().lower() or None,
            "work_mode": (e.get("work_mode") or "").strip().lower() or None,
        }
    return out


# ---------------------------------------------------------- confidence
def confidence(count: int, total: int) -> str:
    """High / Medium / Low from posting counts alone (never chosen by the model).

    High    : in >= 40% of postings AND at least 8 postings
    Medium  : in >= 15% of postings AND at least 3 postings
    Low     : anything thinner than that
    A small sample (< 20 postings) is capped at Medium: percentages from a
    handful of postings are not strong evidence.
    """
    if total <= 0 or count <= 0:
        return "Low"
    share = count / total
    level = "Low"
    if share >= 0.40 and count >= 8:
        level = "High"
    elif share >= 0.15 and count >= 3:
        level = "Medium"
    if total < 20 and level == "High":
        level = "Medium"
    return level


_ORDER = ["Low", "Medium", "High"]


def outlook_confidence(total: int, cited: list[str]) -> str:
    """Confidence in the hiring outlook, from the facts it cites (never from the model).

    Start from the best confidence among the cited facts, then step down one
    level when fewer than 30 postings were analysed. No cited facts -> Low.
    """
    if not cited:
        return "Low"
    level = max(_ORDER.index(c) for c in cited)
    if total < 30:
        level = max(0, level - 1)
    return _ORDER[level]


def coverage_note(postings: list[dict], extracted: dict[str, dict]) -> str:
    """Say plainly how much the snippets could tell us (they are short)."""
    lengths = sorted(len(p.get("snippet") or "") for p in postings)
    median = lengths[len(lengths) // 2] if lengths else 0
    with_skills = sum(1 for e in extracted.values() if e["skills"])
    return (f"Coverage: job snippets are short (median {median} characters), so skills were found in "
            f"{with_skills} of {len(postings)} postings; skill counts are lower bounds, not full requirements.")


# --------------------------------------------------------------- facts
def build_facts(postings: list[dict], extracted: dict[str, dict]) -> dict:
    """Turn postings + extractions into a facts table: id -> {label, count, of}.

    The brief may only talk about facts in this table; each insight points at a
    fact id and the code copies that fact's count and confidence into it.
    """
    total = len(postings)
    facts: dict[str, dict] = {}

    def add(fid: str, label: str, count: int, of: int):
        if count > 0:
            facts[fid] = {"label": label, "count": count, "of": of}

    # Skills (read by the model, counted by code). Denominator = postings the
    # model actually read, so a failed batch does not silently shrink the share.
    read = len(extracted)
    skill_counts = Counter(s for e in extracted.values() for s in e["skills"])
    for skill, n in skill_counts.most_common(15):
        add(f"skill:{skill}", f"Postings naming the skill '{skill}'", n, read)

    for kind, key in (("seniority", "seniority"), ("work_mode", "work_mode")):
        counts = Counter(e[key] for e in extracted.values() if e[key])
        for value, n in counts.most_common(4):
            add(f"{kind}:{value}", f"Postings stating {kind.replace('_', ' ')} '{value}'", n, read)

    types = Counter((p.get("job_type") or "").strip().lower() for p in postings)
    for value, n in types.most_common(4):
        if value:
            add(f"type:{value}", f"Postings with employment type '{value}'", n, total)

    companies = Counter((p.get("company") or "").strip() for p in postings)
    for name, n in companies.most_common(5):
        if name and n >= 2:
            add(f"company:{name.lower()}", f"Postings from employer '{name}'", n, total)

    pay = pay_summary(postings)
    add("pay:disclosed", "Postings that state pay", pay["disclosed"], total)
    if pay["median"]:
        m = pay["median"]
        facts["pay:median"] = {
            "label": (f"Median mid-point of stated pay: {m['median_mid']:,.0f} {m['currency']} per "
                      f"{m['period']} (range {m['min_low']:,.0f}-{m['max_high']:,.0f}), from {m['n']} postings"),
            "count": m["n"], "of": total,
        }

    for fid, f in facts.items():
        f["confidence"] = confidence(f["count"], f["of"])
        f["percent"] = round(100 * f["count"] / f["of"]) if f["of"] else 0
    return facts


# ----------------------------------------------------- number auditing
def unverified_numbers(text: str, facts: dict, extra_allowed: set[int]) -> list[str]:
    """Numbers in the model's prose that do not match any computed figure.

    Not a hard block: it flags them in the run notes so a reader knows which
    sentences to double-check.
    """
    allowed = set(extra_allowed)
    for f in facts.values():
        allowed |= {f["count"], f["of"], f["percent"]}
        allowed |= {int(n.replace(",", "").split(".")[0]) for n in _NUM.findall(f["label"])}
    found = []
    for raw in _NUM.findall(text or ""):
        try:
            n = int(float(raw.replace(",", "")))
        except ValueError:
            continue
        if n not in allowed and n > 9:  # ignore tiny numbers like "3 key themes"
            found.append(raw)
    return found
