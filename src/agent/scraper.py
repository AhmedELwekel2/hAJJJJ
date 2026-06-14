"""
Live islamweb.net fatwa scraper — replaces the n8n workflow.

Converts the n8n automation into a Python module using httpx (async HTTP)
and regex-based HTML parsing. Extracts structured fatwa data from islamweb.net
search results: title, question, answer, categories, date, and related fatwas.

The scraper is designed for speed: fatwa pages are fetched concurrently with
asyncio (no sequential wait between pages like the n8n version).

Usage:
  from src.agent.scraper import scrape_islamweb
  fatwas = await scrape_islandweb("حكم طواف الحج")
"""

from __future__ import annotations

import asyncio
import re
import sys
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# --- constants ----------------------------------------------------------------
BASE_URL = "https://www.islamweb.net"
SEARCH_URL = "https://www.islamweb.net/ar/fatwa/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ar,en;q=0.9",
}

REQUEST_TIMEOUT = 30  # seconds
CONCURRENT_FATWA_FETCHES = 5  # max parallel fatwa page fetches


def log(msg: str) -> None:
    print(f"[scraper] {msg}", flush=True)


# --- HTML helpers -------------------------------------------------------------
def _strip_html(s: str) -> str:
    """Remove HTML tags and collapse whitespace."""
    if not s:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


# --- step 1: extract fatwa URLs from search page -----------------------------
_FATWA_LINK_RE = re.compile(
    r'href="(/ar/fatwa/(\d+)/([^"#\s]+))"'
)


def _extract_fatwa_urls(html: str) -> list[dict]:
    """Parse the search results page and return deduplicated fatwa links."""
    results: list[dict] = []
    seen: set[str] = set()

    for match in _FATWA_LINK_RE.finditer(html):
        full_path = match.group(1)
        fatwa_id = match.group(2)
        slug = match.group(3)

        # Skip duplicates and category listing pages
        if fatwa_id in seen or len(fatwa_id) < 3:
            continue
        if "/fatawa/" in full_path:
            continue

        seen.add(fatwa_id)
        results.append({
            "fatwa_id": fatwa_id,
            "fatwa_url": f"{BASE_URL}{full_path}",
            "slug": slug,
        })

    return results


# --- step 2: extract structured content from a fatwa page --------------------
def _extract_fatwa_content(html: str, fatwa_id: str, fatwa_url: str) -> dict | None:
    """Parse a fatwa page and return structured content."""
    if not html or len(html) < 100:
        return None

    # Title
    title_match = re.search(r"<title>([^|<]+)", html)
    title = title_match.group(1).strip() if title_match else ""

    # Date — Hijri date pattern
    date_match = re.search(
        r"(\d{1,2}[\s\u00A0]+[\u0600-\u06FF]+[\s\u00A0]+\d{4}[\s\u00A0]+\u0647)", html
    )
    date = date_match.group(1).strip() if date_match else ""

    # Question
    question_match = re.search(
        r"السؤال[\s\S]*?</h3>\s*(?:<div[^>]*>\s*)?([\s\S]*?)"
        r"(?=</div>\s*<div class=\"mainitem|الإجاب|<h3)",
        html,
    )
    question = _strip_html(question_match.group(1)) if question_match else ""

    # Answer
    answer_match = re.search(
        r"الإجاب[\s\S]*?</h3>\s*(?:<div[^>]*>\s*)?([\s\S]*?)"
        r"(?=</div>\s*<div class=\"clear|مواد ذات صلة|<h3)",
        html,
    )
    answer = _strip_html(answer_match.group(1)) if answer_match else ""

    # Categories from breadcrumb
    breadcrumb_section = re.search(
        r"breadcrumb[\s\S]*?</(?:ol|ul|nav)>", html, re.IGNORECASE
    )
    categories: list[str] = []
    if breadcrumb_section:
        for m in re.finditer(
            r'href="/ar/fatawa/\d+/([^"]+)"[^>]*>([^<]+)</a>', breadcrumb_section.group(0)
        ):
            cat = m.group(2).strip()
            if cat:
                categories.append(cat)

    # Related fatwas
    related: list[dict] = []
    for m in re.finditer(
        r'href="(/ar/fatwa/(\d+)/([^"]+))"[^>]*>\s*([^<]{5,})</a>', html
    ):
        if m.group(2) != fatwa_id and m.group(4).strip() and not m.group(4).strip().isdigit():
            related.append({
                "id": m.group(2),
                "title": m.group(4).strip(),
                "url": f"{BASE_URL}{m.group(1)}",
            })
            if len(related) >= 5:
                break

    return {
        "fatwa_id": fatwa_id,
        "fatwa_url": fatwa_url,
        "title": title,
        "date": date,
        "question": question,
        "answer": answer,
        "categories": categories,
        "related_fatwas": related[:5],
        "source": "islamweb",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


# --- main entry point (async) -------------------------------------------------
async def scrape_islamweb(
    query: str,
    max_fatwas: int = 5,
) -> list[dict]:
    """Search islamweb.net for fatwas and return structured content.

    Args:
        query: Arabic search query (e.g. "حكم طواف الحج").
        max_fatwas: Maximum number of fatwa pages to fetch.

    Returns:
        List of fatwa dicts with title, question, answer, etc.
    """
    fatwas: list[dict] = []

    async with httpx.AsyncClient(
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
        follow_redirects=True,
    ) as client:
        # Step 1: Fetch search results page
        search_url = f"{SEARCH_URL}?page=websearch&stxt={quote(query)}"
        log(f"fetching search page: {search_url}")
        resp = await client.get(search_url)
        resp.raise_for_status()
        html = resp.text

        # Step 2: Extract fatwa URLs
        urls = _extract_fatwa_urls(html)
        if not urls:
            log("no fatwas found on search page")
            return fatwas

        urls = urls[:max_fatwas]
        log(f"found {len(urls)} fatwa URLs, fetching concurrently...")

        # Step 3: Fetch fatwa pages concurrently (semaphore limits concurrency)
        semaphore = asyncio.Semaphore(CONCURRENT_FATWA_FETCHES)

        async def _fetch_one(entry: dict) -> dict | None:
            url = entry["fatwa_url"]
            async with semaphore:
                try:
                    r = await client.get(url)
                    r.raise_for_status()
                    return _extract_fatwa_content(r.text, entry["fatwa_id"], url)
                except Exception as exc:
                    log(f"failed to fetch {url}: {exc}")
                    return None

        results = await asyncio.gather(*[_fetch_one(u) for u in urls])

    for fatwa in results:
        if fatwa and fatwa.get("question") and fatwa.get("answer"):
            fatwas.append(fatwa)

    log(f"extracted {len(fatwas)} valid fatwas")
    return fatwas


# --- sync wrapper (for tools that can't be async) -----------------------------
def scrape_islamweb_sync(query: str, max_fatwas: int = 5) -> list[dict]:
    """Synchronous wrapper around scrape_islamweb."""
    return asyncio.run(scrape_islamweb(query, max_fatwas))


# --- CLI smoke test -----------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Test the islamweb scraper.")
    ap.add_argument("query", help="Arabic search query")
    ap.add_argument("-n", type=int, default=3, help="Max fatwas to fetch")
    args = ap.parse_args()

    results = scrape_islamweb_sync(args.query, args.n)
    for i, f in enumerate(results, 1):
        print(f"\n--- Fatwa {i} ---")
        print(f"Title: {f['title']}")
        print(f"URL: {f['fatwa_url']}")
        print(f"Date: {f['date']}")
        print(f"Q: {f['question'][:150]}...")
        print(f"A: {f['answer'][:150]}...")
        print(f"Categories: {' > '.join(f['categories'])}")