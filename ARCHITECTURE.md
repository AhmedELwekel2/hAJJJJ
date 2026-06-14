# Hajj RAG Agent — Architecture

A retrieval-augmented Arabic fiqh assistant for Hajj & Umrah. It answers from a
local knowledge base (a digitized fatwa book) and, when that's insufficient,
**automatically scrapes islamweb.net** — always grounding the final answer in
real sources, never the model's own memory.

---

## 1. Two stages

```
STAGE A — OFFLINE INGESTION (build the knowledge base, run once)
STAGE B — ONLINE SERVING    (answer questions at runtime, CRAG pipeline)
```

---

## 2. System diagram (Mermaid)

```mermaid
flowchart TD
    subgraph A["STAGE A — OFFLINE INGESTION (run once)"]
        PDF["hajj-book.pdf"] --> OCR["ingest/azure_ocr.py<br/>Azure Document Intelligence"]
        OCR --> NORM["ingest/normalize.py<br/>strip tashkeel, fold alef/ya"]
        NORM --> CHUNK["ingest/chunk.py<br/>chunks.jsonl"]
        CHUNK --> EMB["embed/embed.py<br/>Azure text-embedding-3-small"]
        EMB --> CHROMA[("Chroma<br/>persistent vector DB<br/>data/processed/chroma")]
    end

    subgraph B["STAGE B — ONLINE SERVING (CRAG pipeline)"]
        Q["User question (Arabic)"] --> ENTRY{"Entry:<br/>agent/api.py (FastAPI)<br/>or agent/graph.py (CLI)"}
        ENTRY --> RET["retrieve<br/>hybrid search: vector + BM25 (RRF)"]
        RET --> GRADE["grade<br/>LLM judge: do passages<br/>actually answer the question?"]
        GRADE -->|"نعم — sufficient"| ANS["answer<br/>STRICT grounded LLM<br/>(sources only, else refuse)"]
        GRADE -->|"لا — insufficient"| SCRAPE["scrape<br/>agent/scraper.py<br/>live islamweb.net (async)"]
        SCRAPE --> ANS
        ANS --> OUT["Grounded Arabic answer<br/>+ citations / fatwa links"]
    end

    RET <-->|read| CHROMA
    SCRAPE -.->|HTTP| WEB["islamweb.net"]
    EMB -.-> AZ["Azure OpenAI"]
    GRADE -.-> AZ
    ANS -.-> AZ
```

---

## 3. System diagram (ASCII fallback)

```
+=====================================================================+
|  STAGE A — OFFLINE INGESTION (run once)                             |
+=====================================================================+

  hajj-book.pdf
       |
       v
  ingest/azure_ocr.py   --(Azure Document Intelligence)--> azure_layout.json
       |
       v
  ingest/normalize.py   strip tashkeel, fold alef/ya  -> book.md / pages.jsonl
       |
       v
  ingest/chunk.py       split into retrieval units    -> chunks.jsonl
       |
       v
  embed/embed.py        --(Azure text-embedding-3-small)-->  +-----------+
                                                             |  Chroma   |
                                                             | vector DB |
                                                             +-----------+

+=====================================================================+
|  STAGE B — ONLINE SERVING (CRAG pipeline)                          |
+=====================================================================+

  User question (Arabic)
       |
       v
  +-------------------------------------------------------+
  |  agent/api.py (FastAPI)   OR   agent/graph.py (CLI)   |
  |     /chat  /chat/stream  /health        --ask         |
  +-------------------------------------------------------+
       |
       v
  [ retrieve ]  hybrid search (vector + BM25, fused via RRF)  <--read-- Chroma
       |
       v
  [ grade ]  LLM judge: "do these passages actually answer it?"
       |
       +------ نعم (sufficient) -------------------------+
       |                                                 |
       +------ لا (insufficient) ----+                   |
                                     v                   |
                              [ scrape ]                 |
                         live islamweb.net (async) ......> islamweb.net
                                     |                   |
                                     v                   v
                              +--------------------------------+
                              | [ answer ]  STRICT grounded    |
                              | LLM: sources ONLY; if not      |
                              | covered -> "لا تتناول المصادر" |
                              +--------------------------------+
                                     |
                                     v
                        Grounded Arabic answer + citations / fatwa links
```

---

## 4. The serving pipeline nodes (`src/agent/graph.py`)

| Node | Role | Backed by |
|------|------|-----------|
| **retrieve** | Hybrid search (vector + BM25, fused with Reciprocal Rank Fusion) over Chroma | `embed/embed.py` `hybrid_search` |
| **grade** | LLM judges whether local passages truly cover the question (topic, not just style) — replaces an unreliable cosine threshold | Azure `gpt-5.2-chat-2` |
| **scrape** | Runs only when `grade` says insufficient; fetches live fatwas | `agent/scraper.py` (httpx, async, concurrent) |
| **answer** | Strictly grounded generation — uses gathered context only; refuses if uncovered | Azure `gpt-5.2-chat-2` |

**Routing:** `retrieve → grade → (answer | scrape → answer) → END`

> Design note: this is a **Corrective RAG (CRAG)** pipeline, not a free-form
> ReAct loop. Two guarantees: (1) the answer is always grounded in retrieved
> sources, never the model's own knowledge; (2) the islamweb scraper fires
> automatically when local retrieval is judged insufficient.

---

## 5. Retrieval design (hybrid + RRF)

```
query --> normalize_arabic() --+--> Azure embedding --> Chroma vector search (top 30)
                               |
                               +--> BM25 keyword search (top 30)
                                          |
                                          v
                              Reciprocal Rank Fusion (RRF, k=60)
                                          |
                                          v
                                     top-k results
```

Both documents and queries pass through the same `normalize_arabic()` (strip
diacritics, fold alef/ya), so Arabic orthographic variation doesn't split
otherwise-identical words. Vectors live in Chroma; BM25 is rebuilt in-memory
from `chunks.jsonl` each session.

---

## 6. Components & files

| Layer | Files |
|-------|-------|
| Ingestion | `src/ingest/azure_ocr.py`, `normalize.py`, `chunk.py` |
| Embedding / Search | `src/embed/embed.py` (Chroma store + hybrid retriever) |
| Agent (serving) | `src/agent/graph.py` (CRAG pipeline), `scraper.py` (islamweb), `tools.py` (shared handles + tool fns) |
| Static RAG (legacy) | `src/generate/answer.py`, `src/generate/api.py` (pre-agent pipeline) |
| HTTP API | `src/agent/api.py` — `/chat`, `/chat/stream`, `/health` |
| Persistent data | `data/processed/chroma/`, `chunks.jsonl`, `pages.jsonl` |

---

## 7. External dependencies

- **Azure OpenAI** — `text-embedding-3-small` (retrieval) + `gpt-5.2-chat-2` (grade + answer)
- **Azure Document Intelligence** — PDF OCR/layout (ingestion only)
- **islamweb.net** — live fatwa source, scraped at runtime
- **Chroma** — local persistent vector store (file-based, no server)
- Config: `src/.env` (`AZURE_OPENAI_*`, `AZURE_AI_*`)

---

## 8. Current knowledge base (snapshot)

- **187** items in Chroma: **134** book chunks + **53** book-fatwa chunks.
- **0** scraped islamweb fatwas persisted — scraped fatwas are currently used for
  one answer then discarded (no auto-save node yet).

---

## 9. How to run

```powershell
# one-shot
python -m src.agent.graph --question "ما حكم طواف الإفاضة؟"

# interactive
python -m src.agent.graph --ask

# HTTP server (http://localhost:8000)
python -m src.agent.api
```
