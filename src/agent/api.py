"""
FastAPI service exposing the LangGraph Hajj RAG agent.

Replaces the previous static RAG API (src/generate/api.py) with an intelligent
agent that can search the local knowledge base, scrape islamweb.net, save
fatwas, and generate grounded answers — all orchestrated by LangGraph.

Endpoints:
  GET  /health          liveness + stats
  POST /chat            {"message": "…"} -> {answer, tool_calls}
  POST /chat/stream     SSE streaming of the agent's response

Run:  uvicorn src.agent.api:app --reload
      python -m src.agent.api          # serves on :8000
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]

# Shared agent instance (built once at startup)
_agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the LangGraph agent and warm up handles on startup."""
    global _agent

    load_dotenv(ROOT / "src" / ".env")

    from src.agent.tools import _ensure_state
    _ensure_state()

    from src.agent.graph import create_agent
    _agent = create_agent()

    print("[agent-api] agent compiled and ready ✓", flush=True)
    yield

    _agent = None
    print("[agent-api] shutdown", flush=True)


app = FastAPI(
    title="Hajj RAG Agent",
    description="LangGraph agent combining local RAG + live islamweb scraping.",
    version="2.0.0",
    lifespan=lifespan,
)


# --- request / response models ------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Arabic question or request about Hajj/Umrah.")


class ToolCallInfo(BaseModel):
    tool: str
    args: dict
    result_preview: str = ""


class ChatResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCallInfo] = []


class HealthResponse(BaseModel):
    status: str
    chunks: int
    model: str


# --- endpoints ----------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if not _agent:
        raise HTTPException(status_code=503, detail="agent not ready")
    from src.agent.tools import _ensure_state
    s = _ensure_state()
    return HealthResponse(
        status="ok",
        chunks=s["col"].count(),
        model=s.get("chat_deployment", "unknown"),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Send a message to the agent and get a complete response."""
    if not _agent:
        raise HTTPException(status_code=503, detail="agent not ready")

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    try:
        result = _agent.invoke({"messages": [HumanMessage(content=req.message)]})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"agent failed: {exc}") from exc

    # Extract the final answer (last AI message without tool calls)
    answer = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            answer = msg.content
            break

    # Extract tool call traces for transparency
    tool_calls: list[ToolCallInfo] = []
    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append(ToolCallInfo(
                    tool=tc["name"],
                    args=tc.get("args", {}),
                ))
        elif isinstance(msg, ToolMessage):
            # Attach result preview to the last matching tool call
            if tool_calls:
                tool_calls[-1].result_preview = str(msg.content)[:200]

    if not answer:
        answer = result["messages"][-1].content if result["messages"] else "لم يتم العثور على إجابة."

    return ChatResponse(answer=answer, tool_calls=tool_calls)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Stream the agent's response using Server-Sent Events (SSE)."""
    if not _agent:
        raise HTTPException(status_code=503, detail="agent not ready")

    from langchain_core.messages import HumanMessage
    from fastapi.responses import StreamingResponse
    import json

    async def _event_generator():
        try:
            # Stream events from the LangGraph agent
            async for event in _agent.astream_events(
                {"messages": [HumanMessage(content=req.message)]},
                version="v2",
            ):
                kind = event.get("event", "")

                if kind == "on_chat_model_stream":
                    # Token-by-token streaming from the LLM
                    token = event["data"]["chunk"].content
                    if token:
                        yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

                elif kind == "on_tool_start":
                    tool_name = event.get("name", "unknown")
                    yield f"data: {json.dumps({'type': 'tool_start', 'tool': tool_name}, ensure_ascii=False)}\n\n"

                elif kind == "on_tool_end":
                    tool_name = event.get("name", "unknown")
                    output = str(event["data"].get("output", ""))[:200]
                    yield f"data: {json.dumps({'type': 'tool_end', 'tool': tool_name, 'preview': output}, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def main() -> None:
    import uvicorn
    uvicorn.run("src.agent.api:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()