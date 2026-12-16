"""Fetch parallel en/hi/te Wikipedia articles through the MediaWiki API."""
import hashlib
import json
import re
import time

import requests

from indic_rag.config import ROOT
from indic_rag.utils import normalize

HEADERS = {
    "User-Agent": (
        "indic-rag-portfolio/0.1 "
        "(https://github.com/aarthikothapally/indic-rag; aarthi.kothapally20@gmail.com)"
    )
}
CACHE_DIR = ROOT / "data" / "raw" / "wiki_cache"
MAX_CHARS = 12000
PAUSE = 1.0  # seconds between real network requests
MAX_RETRIES = 6


def _api(lang: str, params: dict) -> dict:
    base = {"format": "json", "formatversion": "2", "redirects": "1"}
    all_params = {**base, **params}

    key = hashlib.md5(json.dumps([lang, all_params], sort_keys=True).encode()).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url = f"https://{lang}.wikipedia.org/w/api.php"

    for attempt in range(MAX_RETRIES):
        resp = requests.get(url, params=all_params, headers=HEADERS, timeout=30)
        if resp.status_code == 429:
            try:
                wait = float(resp.headers.get("Retry-After", 0))
            except ValueError:
                wait = 0
            wait = min(wait or 5 * (2**attempt), 120)
            print(f"  rate limited, waiting {wait:.0f}s ...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        data = resp.json()
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(PAUSE)
        return data

    resp.raise_for_status()
    raise RuntimeError("Wikipedia kept rate limiting; try again later")


def clean_text(text: str) -> str:
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return normalize(text)[:MAX_CHARS]


def get_article(lang: str, title: str) -> tuple[str, str] | None:
    """Return (resolved_title, clean_text) or None if the page does not exist."""
    data = _api(
        lang,
        {"action": "query", "titles": title, "prop": "extracts", "explaintext": "1"},
    )
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    page = pages[0]
    return page["title"], clean_text(page.get("extract", ""))


def get_langlink(en_title: str, target_lang: str) -> str | None:
    """Find the title of the same article in another language."""
    data = _api(
        "en",
        {
            "action": "query",
            "titles": en_title,
            "prop": "langlinks",
            "lllang": target_lang,
        },
    )
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    links = pages[0].get("langlinks", [])
    return links[0]["title"] if links else None