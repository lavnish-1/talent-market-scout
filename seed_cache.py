"""Copy a saved real Jooble response (from explore/) into the scout's cache.

Usage:
    python seed_cache.py "Data Analyst" "Bangalore" explore/data_analyst_bangalore.json

Why: when the API is temporarily blocked, the pipeline can still run on a
genuine earlier response for exactly that query (page 1). Nothing is invented:
the file is what Jooble returned. Label any sample run made this way as
"replayed from cache" in the README.
"""
import json
import sys
from pathlib import Path

from scout.providers import jooble

if len(sys.argv) != 4:
    raise SystemExit(__doc__)

keywords, location, src = sys.argv[1], sys.argv[2], Path(sys.argv[3])
data = json.loads(src.read_text(encoding="utf-8"))
if not data.get("jobs"):
    raise SystemExit("That file has no jobs in it; nothing to seed.")

target = jooble._cache_file(keywords, location, 1)
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(data, indent=2), encoding="utf-8")
print(f"seeded {len(data['jobs'])} jobs for '{keywords}' / '{location}' -> {target}")
