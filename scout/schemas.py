"""Pydantic models the LLM must fill in (structured output, not free text)."""

from __future__ import annotations

from typing import Optional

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
