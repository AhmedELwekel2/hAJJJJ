"""Batch evaluation of the Hajj RAG pipeline over 25 questions."""
import sys
import io
import contextlib
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from dotenv import load_dotenv
load_dotenv(Path.cwd() / "src" / ".env")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import AIMessage, HumanMessage
from src.agent.tools import _ensure_state
from src.agent.graph import create_agent

QUESTIONS = [
    # --- core arkan / wajibat (should be IN the book) ---
    "ما حكم طواف الإفاضة؟",
    "ما هي أركان الحج؟",
    "ما حكم الوقوف بعرفة؟",
    "ما هو وقت الوقوف بعرفة؟",
    "ما حكم المبيت بمزدلفة؟",
    "ما حكم رمي الجمرات؟",
    "ما وقت رمي جمرة العقبة يوم النحر؟",
    "ما حكم طواف الوداع؟",
    "ما حكم السعي بين الصفا والمروة؟",
    "ما هي محظورات الإحرام؟",
    "ما حكم من ترك واجبا من واجبات الحج؟",
    "ما هي مواقيت الإحرام المكانية؟",
    "ما الفرق بين التمتع والقران والإفراد؟",
    "ما حكم الحلق أو التقصير في الحج؟",
    "ما حكم تجاوز الميقات بدون إحرام؟",
    # --- finer / edge cases (may need scraping) ---
    "ما حكم رمي الجمرات قبل الزوال في أيام التشريق؟",
    "ما حكم من جامع زوجته قبل التحلل الأول؟",
    "ما حكم الحج عن الميت؟",
    "هل يجوز للمرأة الحج بدون محرم؟",
    "ما حكم تأخير طواف الإفاضة إلى آخر ذي الحجة؟",
    "ما حكم استعمال الطيب بعد التحلل الأول؟",
    "ما حكم من نسي رمي الجمرات حتى رجع إلى بلده؟",
    "ما حكم الإحرام من جدة لمن قدم بالطائرة؟",
    "ما حكم لبس الكمامة للمحرم؟",
    "ما حكم الحج بمال فيه شبهة؟",
]


def main():
    _ensure_state()
    agent = create_agent()
    rows = []
    for i, q in enumerate(QUESTIONS, 1):
        # Capture node logs to detect path, but keep the final state for truth.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            state = agent.invoke({"messages": [HumanMessage(content=q)]})
        sufficient = state.get("local_sufficient", False)
        used_web = state.get("used_web", False)
        web_n = len(state.get("web_fatwas", []) or [])
        answer = ""
        for m in reversed(state["messages"]):
            if isinstance(m, AIMessage) and m.content:
                answer = m.content
                break
        refused = "لا تتناول المصادر المتاحة" in answer
        if refused:
            path = "REFUSED"
        elif used_web:
            path = f"WEB(scraped {web_n})"
        else:
            path = "LOCAL"
        rows.append((i, path, refused, q, answer))
        print(f"[{i:>2}] {path:<16} | {q}", flush=True)

    # Summary
    n = len(rows)
    local = sum(1 for r in rows if r[1] == "LOCAL")
    web = sum(1 for r in rows if r[1].startswith("WEB"))
    refused = sum(1 for r in rows if r[2])
    print("\n" + "=" * 70)
    print(f"TOTAL={n}  LOCAL={local}  WEB={web}  REFUSED={refused}")
    print("=" * 70)

    # Full answers dumped to file
    with open("eval_results.md", "w", encoding="utf-8") as f:
        f.write(f"# RAG Evaluation — {n} Hajj questions\n\n")
        f.write(f"LOCAL={local} | WEB(scraped)={web} | REFUSED={refused}\n\n")
        for i, path, ref, q, ans in rows:
            f.write(f"## {i}. [{path}] {q}\n\n{ans}\n\n---\n\n")
    print("Full answers -> eval_results.md")


if __name__ == "__main__":
    main()
