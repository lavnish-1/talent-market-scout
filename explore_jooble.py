"""Throwaway helper: call Jooble once and save the raw response to explore/.

The base URL comes from JOOBLE_BASE_URL in .env (default: https://jooble.org/api),
because a Jooble key may only work on the country site it was issued for.
"""
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
key = os.environ["JOOBLE_API_KEY"]
base = os.getenv("JOOBLE_BASE_URL", "https://jooble.org/api").rstrip("/")
keywords, location = sys.argv[1], sys.argv[2]

print("endpoint host:", base.split("//")[-1].split("/")[0])  # host only, never the key

try:
    resp = requests.post(
        f"{base}/{key}",
        json={"keywords": keywords, "location": location, "page": 1},
        timeout=20,
    )
except requests.RequestException as exc:
    # Never print the exception text: the key is inside the URL.
    raise SystemExit(f"Request failed: {type(exc).__name__}")

print("status:", resp.status_code)
if resp.status_code != 200:
    ctype = resp.headers.get("content-type", "")
    print("content-type:", ctype)
    # An HTML body means the request was blocked before reaching the API.
    raise SystemExit("Blocked or rejected (HTML page)." if "html" in ctype else resp.text[:300])

data = resp.json()
Path("explore").mkdir(exist_ok=True)
name = f"{keywords}_{location}".replace(" ", "_").lower()
Path(f"explore/{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

print("totalCount:", data.get("totalCount"))
print("jobs on this page:", len(data.get("jobs", [])))
for job in data.get("jobs", [])[:3]:
    print(json.dumps(job, indent=2)[:600])
