"""
LangGraph agent for Hajj RAG — a deterministic, grounded CRAG pipeline.

Earlier this was a free-form ReAct loop where the LLM chose tools at will. That
let the model answer out-of-scope questions (e.g. Ramadan fiqh) straight from
its own training knowledge, presented as if sourced — and it never reached for
the islamweb scraper because retrieval *looked* relevant by cosine alone (an
out-of-domain fiqh question scores ~0.50, as high as a real Hajj question).

This version enforces two guarantees:
  1. The answer is ALWAYS grounded in retrieved sources. The model is never the
     source of facts — if the gathered context doesn't cover the question, the
     answer node says so instead of guessing.
  2. When the local knowledge base is insufficient, the pipeline AUTOMATICALLY
     scrapes islamweb.net — and the sufficiency check is an LLM grader (judges
     topic, not orthographic style), not a cosine threshold that can't tell a
     Ramadan question from a Hajj one.

Pipeline:
    retrieve ─► grade ──"sufficient"──► answer
                  └─────"insufficient"─► scrape ─► answer

Usage:
  from src.agent.graph import create_agent, run_agent
  result = run_agent("ما حكم طواف الإفاضة؟")
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]

# How many fatwas to scrape when local retrieval is judged insufficient.
SCRAPE_MAX_FATWAS = 3
# Local hits to retrieve / use as context.
LOCAL_K = 6


def log(msg: str) -> None:
    print(f"[graph] {msg}", flush=True)


# --- agent state --------------------------------------------------------------
class AgentState(TypedDict):
    """State that flows through the pipeline."""
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    local_hits: list[dict]
    web_fatwas: list[dict]
    local_sufficient: bool
    used_web: bool


# --- context builders ---------------------------------------------------------
def _format_local(hits: list[dict]) -> str:
    """Format local Chroma hits as numbered, citable sources."""
    blocks = []
    for i, h in enumerate(hits, start=1):
        m = h["meta"]
        head = m.get("heading_path") or m.get("topic_title") or ""
        if m.get("source") == "islamweb":
            src = f"إسلام ويب — {m.get('fatwa_url', '')}"
        else:
            ps, pe = m.get("page_start", 0), m.get("page_end", 0)
            pages = f"ص {ps}" + (f"-{pe}" if pe != ps else "")
            src = f"{head} — {pages}"
        blocks.append(f"[مقطع محلي {i}] (المصدر: {src})\n{h['text'].strip()}")
    return "\n\n---\n\n".join(blocks)


def _format_web(fatwas: list[dict]) -> str:
    """Format scraped islamweb fatwas as numbered, citable sources."""
    blocks = []
    for i, f in enumerate(fatwas, start=1):
        title = f.get("title", "")
        url = f.get("fatwa_url", "")
        q = f.get("question", "").strip()
        a = f.get("answer", "").strip()
        blocks.append(
            f"[فتوى إسلام ويب {i}] (العنوان: {title} — الرابط: {url})\n"
            f"السؤال: {q}\n\nالجواب: {a}"
        )
    return "\n\n---\n\n".join(blocks)


# --- pipeline nodes -----------------------------------------------------------
def _retrieve_node(state: AgentState) -> dict:
    """Hybrid (vector + BM25) search over the local Chroma store."""
    from src.agent.tools import _ensure_state
    from src.embed.embed import hybrid_search

    s = _ensure_state()
    # The question is the latest human message.
    question = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            question = msg.content
            break

    hits = hybrid_search(
        question, k=LOCAL_K, col=s["col"], client=s["embed_client"],
        deployment=s["embed_deployment"], chunks=s.get("chunks"), bm25=s.get("bm25"),
    )
    log(f"retrieved {len(hits)} local hits")
    return {"question": question, "local_hits": hits}


def _grade_node(state: AgentState) -> dict:
    """LLM grader: do the retrieved local passages actually answer the question?

    This replaces a cosine threshold, which can't distinguish an out-of-domain
    fiqh question (stylistically similar, ~0.50) from an in-domain one.
    """
    from src.agent.tools import _ensure_state
    s = _ensure_state()

    hits = state["local_hits"]
    if not hits:
        log("grade: no local hits → insufficient")
        return {"local_sufficient": False}

    # Show exactly which passages the grader is judging.
    log(f"grade: judging {len(hits)} retrieved passage(s):")
    for i, h in enumerate(hits, start=1):
        m = h["meta"]
        head = m.get("heading_path") or m.get("topic_title") or "(بلا عنوان)"
        ps, pe = m.get("page_start", 0), m.get("page_end", 0)
        loc = m.get("fatwa_url") if m.get("source") == "islamweb" else f"ص {ps}-{pe}"
        log(f"   [{i}] {head[:60]} — {loc}")

    context = _format_local(hits)
    grader_system = (
        "أنت مقيّم استرجاع. مهمتك أن تحكم هل المقاطع المسترجَعة تتناول موضوع "
        "السؤال وتكفي للإجابة عنه إجابة مباشرة وموثوقة. انتبه: التشابه في الأسلوب "
        "الفقهي لا يكفي — يجب أن تتناول المقاطع نفس المسألة المسؤول عنها تحديدًا. "
        "أعِد كائن JSON فقط بالشكل التالي دون أي نص إضافي: "
        '{"sufficient": true|false, "reason": "سبب موجز في جملة واحدة"}'
    )
    user_msg = (
        f"السؤال: {state['question']}\n\n"
        f"المقاطع المسترجَعة:\n\n{context}\n\n"
        "هل تتناول هذه المقاطع مسألة السؤال وتكفي للإجابة عنه؟ أعِد JSON فقط."
    )
    resp = s["chat_client"].chat.completions.create(
        model=s["chat_deployment"],
        messages=[
            {"role": "system", "content": grader_system},
            {"role": "user", "content": user_msg},
        ],
    )
    raw = resp.choices[0].message.content.strip()

    # Parse the JSON verdict; fall back to keyword scan if the model strays.
    sufficient, reason = False, raw
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(m.group(0) if m else raw)
        sufficient = bool(data.get("sufficient", False))
        reason = str(data.get("reason", "")).strip()
    except (json.JSONDecodeError, AttributeError, TypeError):
        sufficient = "نعم" in raw and "لا" not in raw.split()

    log(f"grade → {'SUFFICIENT' if sufficient else 'INSUFFICIENT'} | السبب: {reason}")
    return {"local_sufficient": sufficient}


def _route_after_grade(state: AgentState) -> str:
    """If local is sufficient, answer; otherwise scrape islamweb first."""
    return "answer" if state.get("local_sufficient") else "scrape"


def _scrape_node(state: AgentState) -> dict:
    """Local was insufficient — fetch fresh fatwas from islamweb.net."""
    from src.agent.scraper import scrape_islamweb_sync

    log(f"local insufficient → scraping islamweb for: {state['question']!r}")
    fatwas = scrape_islamweb_sync(state["question"], SCRAPE_MAX_FATWAS)
    log(f"scraped {len(fatwas)} fatwas")
    return {"web_fatwas": fatwas, "used_web": True}


def _answer_node(state: AgentState) -> dict:
    """Generate a strictly grounded answer from the gathered context only.

    The model is forbidden from using its own knowledge: if neither the local
    passages nor any scraped fatwa covers the question, it must say so.
    """
    from src.agent.tools import _ensure_state
    s = _ensure_state()

    parts = []
    if state.get("local_hits"):
        parts.append(_format_local(state["local_hits"]))
    if state.get("web_fatwas"):
        parts.append(_format_web(state["web_fatwas"]))
    context = "\n\n===\n\n".join(parts) if parts else "(لا توجد مصادر)"

    answer_system = (
        "أنت مساعد فقهي تجيب اعتمادًا على «المصادر» المرفقة في السياق فقط.\n"
        "قواعد صارمة:\n"
        "1. أجب فقط مما ورد في المصادر المرفقة. لا تستعمل معلوماتك العامة أو أي "
        "مصدر خارجها إطلاقًا.\n"
        "2. إذا لم تتناول المصادر مسألة السؤال، فقل حرفيًا: «لا تتناول المصادر "
        "المتاحة هذه المسألة» — ولا تخمّن ولا تستنتج من خارج النص.\n"
        "3. اذكر في نهاية كل حكم مصدره (عنوان القسم ورقم الصفحة، أو رابط الفتوى).\n"
        "4. أجب بالعربية الفصحى بوضوح."
    )
    user_msg = (
        f"المصادر:\n\n{context}\n\n"
        f"السؤال: {state['question']}\n\n"
        "أجب من المصادر أعلاه فقط، مع ذكر المصدر. وإن لم تتناولها المصادر فصرّح بذلك."
    )
    resp = s["chat_client"].chat.completions.create(
        model=s["chat_deployment"],
        messages=[
            {"role": "system", "content": answer_system},
            {"role": "user", "content": user_msg},
        ],
    )
    answer = resp.choices[0].message.content.strip()
    return {"messages": [AIMessage(content=answer)]}


# --- graph builder ------------------------------------------------------------
def create_agent():
    """Build and compile the deterministic grounded RAG pipeline.

    Graph: retrieve → grade → (answer | scrape → answer) → END
    Accepts {"messages": [HumanMessage(...)]} and appends the final AIMessage.
    """
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("grade", _grade_node)
    graph.add_node("scrape", _scrape_node)
    graph.add_node("answer", _answer_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", _route_after_grade, {"answer": "answer", "scrape": "scrape"}
    )
    graph.add_edge("scrape", "answer")
    graph.add_edge("answer", END)

    return graph.compile()


# --- convenience runners ------------------------------------------------------
def run_agent(question: str) -> str:
    """Run a single question through the pipeline and return the final answer."""
    from src.agent.tools import _ensure_state
    _ensure_state()  # warm up handles

    agent = create_agent()
    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            return msg.content
    return result["messages"][-1].content


def run_interactive() -> None:
    """Interactive CLI loop — keep asking questions until the user exits."""
    from src.agent.tools import _ensure_state
    _ensure_state()

    agent = create_agent()
    print("\n🕋 وكيل الحج والعمرة — اطرح سؤالك (أو اكتب 'exit' للخروج)")
    print("=" * 60)

    while True:
        try:
            question = input("\n🔎 سؤال> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question or question.lower() in ("exit", "quit", "q"):
            break

        print("\n⏳ جاري المعالجة...")
        result = agent.invoke({"messages": [HumanMessage(content=question)]})
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                print(f"\n{'=' * 60}")
                print(msg.content)
                print("=" * 60)
                break

    print("\n👋 مع السلامة")


# --- CLI entry point ----------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Hajj RAG grounded pipeline")
    ap.add_argument("--question", type=str, help="Ask one question and exit")
    ap.add_argument("--ask", action="store_true", help="Interactive mode")
    args = ap.parse_args()

    load_dotenv(ROOT / "src" / ".env")

    if args.ask:
        run_interactive()
    elif args.question:
        answer = run_agent(args.question)
        print(f"\n{'=' * 60}")
        print(answer)
        print("=" * 60)
    else:
        ap.error("pass --question \"…\" or --ask")
