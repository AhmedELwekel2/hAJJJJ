"""
LangGraph agent for Hajj RAG — orchestrates tool-calling with a state graph.

The agent uses a ReAct-style loop:
  1. LLM receives the user message and decides which tools to call
  2. Tools execute (search_local, search_islamweb, save_fatwas, generate_answer)
  3. Tool results feed back to the LLM
  4. LLM can call more tools or produce a final answer
  5. Loop ends when the LLM produces a response with no tool calls

The graph is designed to support both:
  - Simple tool-calling (user specifies what to do)
  - Autonomous reasoning (LLM decides the best strategy)

Usage:
  from src.agent.graph import create_agent, run_agent
  result = run_agent("ما حكم طواف الإفاضة؟")
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import AzureChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]

# --- system prompt ------------------------------------------------------------
SYSTEM_PROMPT = """\
أنت مساعد فقهي ذكي متخصص في أحكام الحج والعمرة. لديك القدرة على:
1. البحث في قاعدة البيانات المحلية (كتاب الحج والعمرة + الفتاوى المحفوظة مسبقاً)
2. البحث المباشر في موقع islamweb.net لجلب فتاوى جديدة
3. حفظ الفتاوى الجديدة في قاعدة البيانات للاستفادة منها مستقبلاً
4. توليد إجابات مُوثّقة بالأدلة والمصادر

استراتيجية العمل:
- عندما يسألك المستخدم سؤالاً فقهياً: ابحث في قاعدة البيانات المحلية أولاً باستخدام search_local.
  إذا لم تجد إجابة كافية، ابحث في islamweb باستخدام search_islamweb.
  ثم استخدم generate_answer للإجابة بناءً على كل ما جمعته.
- إذا طلب المستخدم البحث في الإنترنت مباشرة: استخدم search_islamweb.
- إذا طلب المستخدم حفظ فتاوى: استخدم save_fatwas بعد البحث.
- يمكنك استخدام أكثر من أداة في نفس الرد لتحقيق أفضل نتيجة.

أجب دائماً باللغة العربية الفصحى مع ذكر المصادر.
"""


# --- agent state --------------------------------------------------------------
class AgentState(TypedDict):
    """State that flows through the LangGraph nodes."""
    messages: Annotated[list[BaseMessage], add_messages]


# --- LLM factory --------------------------------------------------------------
def _make_llm() -> AzureChatOpenAI:
    """Create the Azure OpenAI LLM bound with tools."""
    from src.agent.tools import ALL_TOOLS

    return AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.2-chat-2"),
        temperature=0,
    ).bind_tools(ALL_TOOLS)


# --- graph nodes --------------------------------------------------------------
def _agent_node(state: AgentState) -> dict:
    """The LLM reasoning node — decides which tools to call."""
    llm = _make_llm()

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)

    return {"messages": [response]}


# --- graph builder ------------------------------------------------------------
def create_agent() -> StateGraph:
    """Build and compile the LangGraph agent.

    Graph structure:
        __start__ → agent → (tool_condition) → tools → agent → ...
                           → (no tools)      → __end__

    Returns a compiled Runnable that accepts {"messages": [...]}.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("agent", _agent_node)

    from src.agent.tools import ALL_TOOLS
    tool_node = ToolNode(tools=ALL_TOOLS)
    graph.add_node("tools", tool_node)

    # Edges
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


# --- convenience runners ------------------------------------------------------
def run_agent(question: str) -> str:
    """Run a single question through the agent and return the final answer.

    Initializes shared state, runs the graph to completion, and extracts
    the last AI message as the response.
    """
    from src.agent.tools import _ensure_state
    _ensure_state()  # warm up handles

    agent = create_agent()
    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    # Extract the last AI message (the final answer)
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            return msg.content

    # Fallback: return the last message content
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

        # Print all AI messages (the agent may have intermediate thoughts)
        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                print(f"\n{'=' * 60}")
                print(msg.content)
                print("=" * 60)

    print("\n👋 مع السلامة")


# --- CLI entry point ----------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Hajj RAG LangGraph Agent")
    ap.add_argument("--question", type=str, help="Ask one question and exit")
    ap.add_argument("--ask", action="store_true", help="Interactive mode")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")

    if args.ask:
        run_interactive()
    elif args.question:
        answer = run_agent(args.question)
        print(f"\n{'=' * 60}")
        print(answer)
        print("=" * 60)
    else:
        ap.error("pass --question \"…\" or --ask")