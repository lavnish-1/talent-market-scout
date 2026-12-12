"""Tunable limits in one place, so every threshold can be explained and changed."""

import os

# --- Clarifying pause -------------------------------------------------------
# Ask at most this many rounds of questions. After that, proceed with the best
# guess and record the guess as an assumption (a vague answer must not trap
# the run in an endless question loop).
MAX_CLARIFY_ROUNDS = 2

# --- Search and retry loop --------------------------------------------------
MIN_RELEVANT_POSTINGS = 25   # fewer than this -> broaden the search
MAX_BROADEN_RETRIES = 2      # the assessment says "at most twice"
MAX_TOOL_CALLS_PER_FETCH = 6 # cap on how many API calls the model may request

# --- Jobs API (Jooble) ------------------------------------------------------
JOOBLE_BASE_URL = os.getenv("JOOBLE_BASE_URL", "https://jooble.org/api")
REQUEST_TIMEOUT = 20         # seconds
MAX_ATTEMPTS = 3             # tries per call on timeouts, 429 and 5xx
BACKOFF_SECONDS = 1.0        # 1s, 2s, 4s ...
BOT_SCREEN_PAUSE_SECONDS = 8.0  # extra wait when the API answers with an HTML 403
USER_AGENT = "joveo-talent-scout/0.1 (assessment project; python-requests)"
CACHE_DIR = os.getenv("SCOUT_CACHE_DIR", "cache")

# --- LLM --------------------------------------------------------------------
# Model names change often: check Google AI Studio and set GEMINI_MODEL in .env.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
