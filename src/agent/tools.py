"""
LangChain tools for the Hajj RAG agent.

Defines 4 tools the LLM agent can call:
  1. search_local  — hybrid search the local Chroma vector store (book + cached fatwas)
  2. search_islamweb — live scrape of islamweb.net fatwas
  3. save_fatwas   — embed scraped fatwas into Chroma for future retrieval
  4. generate_answer — produce a grounded Arabic answer from gathered context

All tools are synchronous wrappers — LangGraph's tool node calls them in a
thread pool so the async scraper doesn't block the event loop.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.tools import tool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]

# --- lazy-loaded shared state -------------------------------------------------
# Warm handles are expensive (Chroma connection, Azure clients, BM25 index).
# They're built once on first use and reused across all tool calls within a
# session. This is safe because LangGraph runs tools synchronously in the
# tool-execution node, so there's no concurrency issue.

_state: dict = {}


def _ensure_state() -> dict:
    """Load .env and build warm handles if not already present."""
    if _state:
        return _state

    load_dotenv(ROOT / "src" / ".env")

    from src.embed.embed import build_bm25, get_collection, load_chunks, make_client

    col = get_collection()
    embed_client, embed_deployment = make_client()

    _state.update(
        col=col,
        embed_client=embed_client,
        embed_deployment=embed_deployment,
    )

    # BM25 is built from the local book chunks — fatwas are in Chroma only.
    try:
        chunks = load_chunks()
        _state["bm25"] = build_bm25(chunks)
        _state["chunks"] = chunks
    except SystemExit:
        # Book chunks file may not exist yet (first run, only fatwas)
        _state["bm25"] = None
        _state["chunks"] = []

    # Chat client for answer generation
    from src.generate.answer import make_chat_client
    chat_client, chat_deployment = make_chat_client()
    _state["chat_client"] = chat_client
    _state["chat_deployment"] = chat_deployment

    return _state


def reset_state() -> None:
    """Clear shared state (useful for testing)."""
    _state.clear()


# --- tool implementations -----------------------------------------------------

@tool
def search_local(query: str, k: int = 6) -> str:
    """Search the local knowledge base (Hajj book + previously saved fatwas) using
    hybrid vector + BM25 retrieval.

    Args:
        query: Arabic question or search query about Hajj/Umrah.
        k: Number of top results to return (default 6).

    Returns:
        JSON string with a list of retrieved passages, each containing
        id, score, heading, pages, and full text.
    """
    s = _ensure_state()

    from src.embed.embed import hybrid_search

    # Hybrid search over book chunks
    hits = hybrid_search(
        query,
        k=k,
        col=s["col"],
        client=s["embed_client"],
        deployment=s["embed_deployment"],
        chunks=s.get("chunks"),
        bm25=s.get("bm25"),
    )

    results = []
    for h in hits:
        m = h["meta"]
        results.append({
            "id": h["id"],
            "source": "book" if not m.get("source") else m["source"],
            "score": round(h["score"], 4),
            "heading": m.get("heading_path", ""),
            "topic": m.get("topic_title", ""),
            "pages": f"ص {m['page_start']}" + (f"-{m['page_end']}" if m["page_end"] != m["page_start"] else ""),
            "text": h["text"][:800],
        })

    return json.dumps(results, ensure_ascii=False, indent=2)


@tool
def search_islamweb(query: str, max_fatwas: int = 3) -> str:
    """Search islamweb.net for fatwas matching the query. Fetches fatwa pages
    live from the web, extracts the question and answer from each fatwa.

    Use this when the local knowledge base doesn't have enough information,
    or when the user explicitly asks for fatwas from the web.

    Args:
        query: Arabic search query for islamweb.net (e.g. "حكم طواف الإفاضة").
        max_fatwas: Maximum number of fatwas to fetch (default 3, max 10).

    Returns:
        JSON string with a list of fatwas, each containing title, question,
        answer, categories, date, and URL.
    """
    from src.agent.scraper import scrape_islamweb_sync

    max_fatwas = min(max_fatwas, 10)
    fatwas = scrape_islamweb_sync(query, max_fatwas)

    # Store in state so save_fatwas can access them
    s = _ensure_state()
    s["_pending_fatwas"] = fatwas

    results = []
    for f in fatwas:
        results.append({
            "title": f.get("title", ""),
            "question": f.get("question", "")[:500],
            "answer": f.get("answer", "")[:800],
            "categories": f.get("categories", []),
            "date": f.get("date", ""),
            "url": f.get("fatwa_url", ""),
        })

    if not results:
        return json.dumps({"message": "لم يتم العثور على فتاوى مطابقة"}, ensure_ascii=False)

    return json.dumps(results, ensure_ascii=False, indent=2)


@tool
def save_fatwas() -> str:
    """Save the most recently scraped fatwas into the local vector database (Chroma).
    This makes them available for future search_local calls without re-scraping.

    Call this after search_islamweb when the scraped fatwas contain valuable
    information that should be preserved for future queries.

    Returns:
        A confirmation message with the count of saved fatwas.
    """
    s = _ensure_state()
    fatwas = s.pop("_pending_fatwas", [])

    if not fatwas:
        return json.dumps({"message": "لا توجد فتاوى محفوظة مؤقتاً للحفظ"}, ensure_ascii=False)

    from src.embed.embed import embed_fatwas

    count = embed_fatwas(fatwas)

    # Rebuild BM25 with any newly added fatwas (they're in Chroma, not chunks.jsonl,
    # so BM25 stays the same — but we note the new count)
    col_count = s["col"].count()

    return json.dumps({
        "message": f"تم حفظ {count} فتاوى في قاعدة البيانات",
        "saved": count,
        "total_in_db": col_count,
    }, ensure_ascii=False)


@tool
def generate_answer(question: str, context: str) -> str:
    """Generate a grounded Arabic answer to a Hajj/Umrah question using the
    provided context passages. The answer strictly uses only the provided context
    and cites sources.

    Args:
        question: The Arabic question to answer.
        context: The retrieved context passages (from search_local and/or search_islamweb)
                 formatted as numbered sections.

    Returns:
        The Arabic answer string with source citations.
    """
    s = _ensure_state()

    system_prompt = """\
أنت مساعد فقهي متخصص في أحكام الحج والعمرة، تجيب اعتمادًا على المصادر المرفقة في السياق فقط.

قواعد صارمة يجب الالتزام بها:
1. أجب فقط من «المقاطع» المرفقة في السياق. لا تستعمل معلوماتك العامة أو أي مصدر خارج هذه المقاطع إطلاقًا.
2. إذا لم تكن الإجابة موجودة في المقاطع المرفقة، فقل صراحةً: «لا تتناول المصادر المتاحة هذه المسألة» — ولا تخمّن.
3. اعتمد على نص المقاطع كما هو؛ لا تضف أحكامًا أو تفصيلات غير مذكورة فيها.
4. اذكر في نهاية الإجابة المصدر: عنوان القسم ورقم الصفحة أو رابط الفتوى للمقطع الذي اعتمدت عليه، بين قوسين.
5. أجب باللغة العربية الفصحى، بتفاصيل ووضوح.
6. إذا كان المقطع من islamweb (مصدر إلكتروني)، اذكر رابط الفتوى كمصدر.
"""

    user_msg = (
        f"السياق (مقاطع من الكتاب وفتاوى إسلام ويب):\n\n{context}\n\n"
        f"السؤال: {question}\n\n"
        "أجب اعتمادًا على المقاطع أعلاه فقط، مع ذكر المصدر."
    )

    resp = s["chat_client"].chat.completions.create(
        model=s["chat_deployment"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
    )

    return resp.choices[0].message.content.strip()


# --- tool list (for LangGraph binding) ----------------------------------------
ALL_TOOLS = [search_local, search_islamweb, save_fatwas, generate_answer]