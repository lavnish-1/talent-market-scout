"""Pydantic models the LLM must fill in (structured output, not free text)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    """The model's reading of the hiring request."""

    is_clear: bool = Field(
        description="True if role and location are specific enough to search job postings."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short, targeted questions. Empty when is_clear is true.",
    )
    role: str = Field(description="Best normalised job title, e.g. 'Data Analyst'.")
    location: str = Field(description="Best normalised location, e.g. 'Bangalore, India'.")
    seniority: Optional[str] = Field(default=None, description="e.g. junior, senior, or null.")
    work_mode: Optional[str] = Field(default=None, description="remote, on-site, hybrid, or null.")
    currency: Optional[str] = Field(default=None, description="ISO code such as INR or USD, or null.")


class SearchPlan(BaseModel):
    """A simple plan for gathering postings."""

    title_variants: list[str] = Field(
        description="2-4 job titles employers may use for this role, most common first."
    )
    location: str = Field(description="Location text to send to the jobs API.")
    max_age_days: int = Field(default=30, description="Ignore postings older than this.")
    target_postings: int = Field(default=50, description="How many postings we aim to gather.")
    pages: int = Field(default=1, description="How many result pages to read per title variant.")


# ---------------------------------------------------------------- analysis
class PostingExtraction(BaseModel):
    """What the model READS out of one posting (it never counts anything)."""

    id: str = Field(description="The posting id exactly as given.")
    skills: list[str] = Field(
        default_factory=list,
        description="Up to 8 concrete skills, tools or technologies named in the text. "
        "Only what the text says; never guess.",
    )
    seniority: Optional[str] = Field(
        default=None, description="intern, junior, mid, senior or lead, only if the title says so."
    )
    work_mode: Optional[str] = Field(
        default=None, description="remote, hybrid or on-site, only if the text says so."
    )


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class DraftInsight(BaseModel):
    """The model picks a fact and words it. It does not supply any number."""

    fact_id: str = Field(description="An id from the facts table, copied exactly.")
    statement: str = Field(description="One plain sentence about what this fact means for hiring.")


class DraftRecommendation(BaseModel):
    action: str = Field(description="A concrete step the hiring team can take.")
    rationale: str = Field(description="Why, tied to the facts.")


class BriefDraft(BaseModel):
    """The model's wording of the brief. Numbers and confidence are added by code."""

    summary: str = Field(description="At most 3 sentences on what the postings show.")
    insights: list[DraftInsight] = Field(description="3-6 insights, each tied to one fact id.")
    recommendations: list[DraftRecommendation] = Field(description="2-4 recommendations.")
    hiring_outlook: Outlook = Field(
        description="Favourable (easy to hire), Competitive, or Hard to fill, judged only from the facts."
    )
    outlook_fact_ids: list[str] = Field(
        description="1-3 fact ids from the table that the outlook rests on, copied exactly."
    )
    outlook_rationale: str = Field(description="One or two sentences justifying the outlook, citing those facts.")


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    supporting_postings: int
    out_of: int


class Recommendation(BaseModel):
    action: str
    rationale: str


class TalentBrief(BaseModel):
    """The final deliverable: model wording + code-computed evidence."""

    request: dict
    summary: str
    insights: list[Insight]
    recommendations: list[Recommendation]
    hiring_outlook: Optional[Outlook]
    outlook_confidence: Optional[Confidence] = None
    outlook_rationale: str
    postings_fetched: int
    postings_analysed: int
    run_notes: list[str]
