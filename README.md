# haj_rag — LangGraph Agent for Hajj & Umrah

An intelligent **LangGraph agent** that combines local RAG (retrieval-augmented generation) over a Hajj book with live fatwa scraping from [islamweb.net](https://www.islamweb.net). The agent autonomously decides when to search the local knowledge base, when to scrape the web, and when to generate grounded answers.

## Architecture

```
User Input (Arabic question)
        │
        ▼
┌─────────────────┐
│  LangGraph Agent │ ← GPT-5.2 (Azure OpenAI)
│  (tool-calling)  │
└────────┬─────────┘
         │
    ┌────┴─────────────┐
    ▼                  ▼
┌──────────┐    ┌───────────────┐
│ search_  │    │ search_       │
│ local()  │    │ islamweb()    │
│ Chroma + │    │ Live scrape   │
│ BM25     │    │ islamweb.net  │
└────┬─────┘    └──────┬────────┘
     │                 │
     │           ┌─────┴──────┐
     │           ▼            │
     │    ┌────────────┐      │
     │    │ save_      │      │
     │    │ fatwas()   │      │
     │    │ → Chroma   │      │
     │    └────────────┘      │
     │                        │
     └──────────┬─────────────┘
                ▼
       ┌─────────────────┐
       │ generate_       │
       │ answer()        │
       │ GPT-5.2 grounded│
       └─────────────────┘
```

## Agent Tools

| Tool | Description |
|------|-------------|
| `search_local` | Hybrid vector + BM25 search over book chunks & cached fatwas in Chroma |
| `search_islamweb` | Live search & scrape of islamweb.net fatwas (concurrent HTTP) |
| `save_fatwas` | Embed scraped fatwas into Chroma for future local retrieval |
| `generate_answer` | Generate grounded Arabic answer using retrieved context |

## Project Structure

```
src/
  agent/
    __init__.py       # Package init
    scraper.py        # islamweb.net scraper (replaces n8n workflow)
    tools.py          # LangChain tool definitions (4 tools)
    graph.py          # LangGraph StateGraph agent
    api.py            # FastAPI endpoint (/chat, /chat/stream)
  ingest/
    azure_ocr.py      # Azure Document Intelligence OCR
    chunk.py          # Content-aware chunker
    normalize.py      # Arabic text normalization
  embed/
    embed.py          # Chroma vector store + hybrid search + fatwa embedding
  generate/
    answer.py         # RAG answer generation (GPT-5.2)
    api.py            # Legacy RAG-only API (still available)
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure `.env`

```env
# Azure OpenAI (required)
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5.2-chat-2

# Azure Document Intelligence (for OCR only)
AZURE_AI_ENDPOINT=https://<resource>.cognitiveservices.azure.com
AZURE_AI_KEY=<key>
```

### 3. Prepare the knowledge base (one-time)

```bash
# Step 1: OCR the Hajj book PDF → pages.jsonl
python -m src.ingest.azure_ocr

# Step 2: Chunk into retrieval-ready segments → chunks.jsonl
python -m src.ingest.chunk

# Step 3: Embed chunks into Chroma vector store
python -m src.embed.embed
```

## Usage

### Start the Agent API

```bash
python -m src.agent.api
# → serves on http://localhost:8000
```

**Endpoints:**
- `GET /health` — liveness check + chunk count
- `POST /chat` — `{"message": "ما حكم طواف الإفاضة؟"}` → `{answer, tool_calls}`
- `POST /chat/stream` — SSE streaming response

### Interactive CLI

```bash
# Interactive agent loop
python -m src.agent.graph --ask

# One-shot question
python -m src.agent.graph --question "ما حكم طواف الإفاضة؟"
```

### Example Interactions

**Question (searches both sources):**
```
🔍 سؤال> ما حكم طواف الإفاضة؟
```
Agent → `search_local` + `search_islamweb` → `generate_answer` → grounded answer with citations

**Scrape & save fatwas:**
```
🔍 سؤال> ابحث عن فتاوى عن التلبية واحفظها
```
Agent → `search_islamweb` → `save_fatwas` → "تم حفظ X فتاوى في قاعدة البيانات"

**Local-only question:**
```
🔍 سؤال> ماذا يقول الكتاب عن المبيت بمنى؟
```
Agent → `search_local` → `generate_answer` → answer from book only

### Legacy RAG API (still available)

```bash
python -m src.generate.api          # Old RAG-only endpoint on :8000
python -m src.generate.answer --ask # Old interactive RAG CLI
```

### Embedding / Search Tools

```bash
python -m src.embed.embed              # Embed new chunks
python -m src.embed.embed --force      # Re-embed all
python -m src.embed.embed --ask        # Interactive hybrid search
python -m src.embed.embed --query "حكم التلبية"  # One-shot search
```

## Performance

| Path | Latency |
|------|---------|
| Local RAG only | 4–6s |
| Local + Live web | 8–12s |
| With streaming | First tokens in ~2–3s |

Over time, as more fatwas are saved to Chroma, the agent relies less on live scraping and answers get faster.