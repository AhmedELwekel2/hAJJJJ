# haj_rag — Grounded RAG for Hajj & Umrah

An Arabic fiqh assistant for Hajj & Umrah. It answers from a local knowledge base
(a digitized fatwa book, stored in Chroma) and, when that's insufficient,
**automatically scrapes live fatwas from [islamweb.net](https://www.islamweb.net)** —
always grounding the final answer in real sources, never the model's own memory.

The serving pipeline is a **Corrective RAG (CRAG)** flow built on LangGraph, not
a free-form tool-calling agent.

- **Architecture deep-dive:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **API & customization guide:** [API.md](API.md)

## Pipeline

```
User question (Arabic)
        │
        ▼
   [ retrieve ]  hybrid search (vector + BM25, fused via RRF) over Chroma
        │
        ▼
   [ grade ]  LLM judge: "do these passages actually answer THIS question?"
        │
        ├── نعم (sufficient) ───────────────► [ answer ]
        │                                          ▲
        └── لا (insufficient) ──► [ scrape ] ──────┘
                                  live islamweb.net
        ▼
   Grounded Arabic answer + citations (book pages or fatwa URLs)
```

Two guarantees:
1. **Always grounded** — the answer node uses retrieved sources only; if neither
   the book nor any scraped fatwa covers the question, it says so instead of guessing.
2. **Auto-fallback** — the islamweb scraper fires automatically when the local
   knowledge base is judged insufficient. The grader is an **LLM judge** (reads
   meaning), not a cosine threshold — an out-of-scope fiqh question scores ~0.50,
   as high as an in-scope one, so a numeric threshold can't tell them apart.

## Pipeline nodes (`src/agent/graph.py`)

| Node | Role |
|------|------|
| `retrieve` | Hybrid vector + BM25 search (RRF fusion) over the Chroma store |
| `grade` | LLM judges whether local passages truly cover the question; logs which passages it saw + a one-line reason |
| `scrape` | Runs only on "insufficient" — fetches live fatwas (`src/agent/scraper.py`) |
| `answer` | Strictly grounded generation; refuses if uncovered |

## Project structure

```
src/
  agent/
    scraper.py        # islamweb.net live scraper (httpx, async, concurrent)
    graph.py          # LangGraph CRAG pipeline (retrieve→grade→scrape→answer)
    tools.py          # shared warm handles (Chroma, BM25, Azure clients)
    api.py            # FastAPI: /chat, /chat/stream, /health
  ingest/
    azure_ocr.py      # Azure Document Intelligence OCR
    chunk.py          # content-aware chunker
    normalize.py      # Arabic text normalization (tashkeel/alef-ya folding)
  embed/
    embed.py          # Chroma store + hybrid search + fatwa embedding
  generate/
    answer.py         # legacy static RAG (retrieve→answer, no fallback)
    api.py            # legacy RAG-only API
  .env                # config (Azure keys, deployments)
data/processed/
  chroma/             # persistent vector DB
  chunks.jsonl        # chunked book content
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure `src/.env`
```env
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5.2-chat-2

# OCR only (not needed to serve)
AZURE_AI_ENDPOINT=https://<resource>.cognitiveservices.azure.com
AZURE_AI_KEY=<key>
```
> Config lives in **`src/.env`** (all entry points load it from there).
> `gpt-5.2-chat-2` only supports the default `temperature` (1).

### 3. Build the knowledge base (one-time)
```bash
python -m src.ingest.azure_ocr     # PDF -> OCR/layout
python -m src.ingest.chunk         # -> data/processed/chunks.jsonl
python -m src.embed.embed          # embed chunks into Chroma
```

## Usage

### HTTP API
```bash
python -m src.agent.api            # http://localhost:8000  (docs at /docs)
```
- `GET  /health` — status + chunk count
- `POST /chat` — `{"message": "ما حكم طواف الإفاضة؟"}` →
  `{answer, routing, sources}` where `routing` reports `path` (`local`/`web`/`refused`)
  and `scraped_fatwas`, and `sources` lists the book pages or fatwa URLs used.
- `POST /chat/stream` — SSE (see API.md for the current streaming caveat)

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "ما حكم طواف الإفاضة؟"}'
```

### CLI
```bash
python -m src.agent.graph --question "ما حكم طواف الإفاضة؟"   # one-shot
python -m src.agent.graph --ask                              # interactive
```

### Retrieval / scraper utilities
```bash
python -m src.embed.embed --ask                  # interactive hybrid search (no LLM)
python -m src.embed.embed --query "حكم التلبية"  # one-shot search
python test_scraper.py "حكم طواف الحج"           # test the scraper standalone
python eval_rag.py                               # 25-question evaluation -> eval_results.md
```

## How to customize

Common knobs (full guide in [API.md](API.md)):

| Want to… | Where |
|----------|-------|
| Swap the LLM / embedding model | `src/.env` deployments (re-embed with `--force` if embeddings change) |
| Retrieve more passages | `LOCAL_K` in `src/agent/graph.py` |
| Scrape more/fewer fatwas | `SCRAPE_MAX_FATWAS` in `src/agent/graph.py` |
| Make it scrape more/less often | `grader_system` prompt in `_grade_node` |
| Change answer style / grounding rules | `answer_system` prompt in `_answer_node` |
| Fix/retarget the scraper | `src/agent/scraper.py` |
| Persist scraped fatwas (self-improving loop) | add a `save` node calling `embed_fatwas` (see API.md §6) |

## Notes

- **Knowledge base snapshot:** 187 items in Chroma (134 book chunks + 53
  book-fatwa chunks). The book is a *fatwa collection*, so it lacks systematic
  "definition/list" sections — questions like "أركان الحج" often fall back to the
  web because retrieval surfaces the intro instead of a clean enumeration.
- **Scraped fatwas are not yet persisted** — they're used for one answer then
  discarded. Enabling auto-save (above) turns this into a self-improving loop.
- **Legacy static RAG** (`src/generate/`) is still available: book-only,
  retrieve→answer, no web fallback.
```bash
python -m src.generate.api          # legacy RAG-only API
python -m src.generate.answer --ask # legacy interactive RAG CLI
```
