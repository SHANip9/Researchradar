# ResearchRadar — System Architecture

ResearchRadar is organized into five cohesive subpackages inside `core/` (`infra`, `ingestion`, `rag`, `agents`, `evaluation`), coordinated by `core/engine.py` and rendered by `app.py`.

## High-Level Architecture

```mermaid
graph TD
    subgraph UI ["Streamlit UI (app.py, @st.cache_resource)"]
        U0["Sidebar Library (Upload, Scope, Auto-Eval Toggle)"]
        U1["Research Tab (Command Bar + Streaming Chat + Evidence Panel)"]
        U2["Paper Analysis Tab (Heuristic Profile + Matrix)"]
        U3["Evals Tab (Per-Session Proxy Tracker)"]
        U4["Health Tab (Ops, Latency, Error Rate)"]
    end

    subgraph Agents ["core/agents/ & memory/"]
        R1["query_router.py (Routing, Stripped eval_query, <=3-Word Follow-Up)"]
        R2["plugins.py (Debate, Compare, Summarize, Predict)"]
        R3["workflow/ (7-Stage Agent + Live Progress)"]
        R4["memory/ (5-Turn History + Workflow Cache)"]
    end

    subgraph RAG ["core/rag/"]
        RET1["retriever.py (Dense + Cached BM25 + RRF k=60)"]
        RET2["reranker.py (ms-marco-TinyBERT-L-2-v2)"]
        GEN1["llm_handler.py (Google Gemini Streaming & Sync)"]
        GEN2["Offline Fallback (Retrieved Passages Only)"]
    end

    subgraph Ingestion ["core/ingestion/ & core/engine.py"]
        I1["pdf_processor.py (Line-by-Line Headings, New Chunk per Heading)"]
        I2["embedder.py (all-MiniLM-L6-v2, 384-d)"]
        I3["vector_store.py (ChromaDB HNSW, Delete-Before-Upsert)"]
    end

    subgraph Eval ["core/evaluation/ & core/infra/"]
        E1["analytics.py (Heuristic Indicators & Similarity)"]
        E2["ragas_eval.py (On-Demand Per-Session Proxy Scores)"]
        INF["logger.py, metrics.py, security.py"]
    end

    U0 --> I1
    UI --> Agents
    UI --> INF
    Agents --> RET1
    R3 --> RET1
    RET1 --> RET2
    RET2 --> GEN1
    GEN1 -.->|"No key / API error"| GEN2
    I1 --> I2 --> I3 --> RET1
    GEN1 -.->|"On-demand / Auto-eval"| E2
    GEN2 -.->|"On-demand / Auto-eval"| E2
    E1 --> U2
    E2 --> U3
    INF --> U4
```

## Subpackage Responsibilities
- **`core/infra/`**: Logging (`logger.py`), in-process metrics (`metrics.py`), and PDF/input/HTML security (`security.py`).
- **`core/ingestion/`**: `pdfplumber` extraction with 500-page enforcement and strict line-by-line section heading chunking (`pdf_processor.py`), local MiniLM embeddings (`embedder.py`), and thread-safe ChromaDB CRUD with optional `include_embeddings=False` (`vector_store.py`).
- **`core/rag/`**: Dense + thread-safe cached BM25 (chunks stored alongside `BM25Okapi` without embeddings) + RRF (`k=60`) retrieval (`retriever.py`), cross-encoder re-ranking with RRF fallback (`reranker.py`), and Google Gemini (`google-genai`) streaming & non-streaming synthesis with passage-only offline fallback (`llm_handler.py`).
- **`core/agents/`**: Role-prompted single-model agents (`plugins.py`), slash-command router with `<= 3`-word/referential follow-up augmentation and stripped `eval_query` (`query_router.py`), and the 7-stage evidence-grounded `/workflow` intelligence agent (`workflow/`) with live progress callbacks, clickable node evidence buttons, SVG/PNG/MMD/JSON downloads, and cached follow-ups.
- **`core/evaluation/`**: Heuristic paper analytics (`analytics.py`) and session-isolated on-demand RAGAS-style proxy metrics (`ragas_eval.py`).
- **`memory/`**: Bounded 5-turn sliding-window conversation history (`conversation.py`) and per-paper validated workflow JSON cache (`workflow_cache.py`).
- **`core/engine.py`**: High-level facade for `ingest_paper` (builds chunks & embeddings first, deletes old paper chunks, upserts new ones, clears BM25 cache), `delete_paper`, and `clear_database`.

## Multi-User Hosting Note
Chat history, workflow cache, and proxy evaluation logs are scoped to each Streamlit session (`st.session_state`), while the local ChromaDB paper database (`data/chroma_db`) is shared across sessions. Separate storage per user before deploying for multiple concurrent users.

## Attribution
Hybrid BM25 + dense retrieval + cross-encoder re-ranking design inspired by `https://github.com/abh2050/hybrid_rag_with_bm25_reranker`.
