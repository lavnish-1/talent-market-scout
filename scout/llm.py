"""LLM factory. Nodes receive the model from here so tests can swap in a fake."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from scout import config


def get_llm():
    # No temperature argument on purpose: Google's docs say the Gemini 3.x models
    # require the old sampling parameters (temperature, top_p, top_k) to be
    # removed. Repeatability comes from structured output, small fixed schemas
    # and doing all counting in code, not from sampling settings.
    # Reads GOOGLE_API_KEY from the environment.
    # The library default is 6 retries and no timeout, so a rate-limited free-tier
    # key can look frozen for minutes. Fail fast instead; the graph reports it.
    return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, timeout=60, max_retries=2)
