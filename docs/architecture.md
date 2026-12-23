# ResearchRadar — System Architecture

ResearchRadar is organized into five cohesive subpackages inside `core/` (`infra`, `ingestion`, `rag`, `agents`, `evaluation`), coordinated by `core/engine.py` and rendered by `app.py`.

## High-Level Architecture

```mermaid
graph TD
    subgraph UI ["Streamlit UI (app.py)"]
        U1["Research Chat"]
        U2["Paper Analysis (Profile + Evaluation)"]
        U3["System Health"]
    end

    subgraph Agents ["core/agents/ & memory/"]
        R1["query_router.py (Routing + Follow-Up Augmentation)"]
        R2["plugins.py (Role-Prompted Agents)"]
        R3["memory/conversation.py (Last 5 Turns)"]
    end

    subgraph RAG ["core/rag/"]
        RET1["retriever.py (Dense + BM25 + RRF k=60)"]
        RET2["reranker.py (ms-marco-TinyBERT-L-2-v2)"]
        GEN1["llm_handler.py (Google Gemini: gemini-3.5-flash-lite)"]
        GEN2["Offline Fallback (Retrieved Passages Only)"]
    end

    subgraph Ingestion ["core/ingestion/ & core/engine.py"]
        I1["pdf_processor.py (pdfplumber, 1000/150 overlap)"]
        I2["embedder.py (all-MiniLM-L6-v2, 384-d)"]
        I3["vector_store.py (ChromaDB HNSW cosine)"]
    end

    subgraph Eval ["core/evaluation/ & core/infra/"]
        E1["analytics.py (Heuristic Indicators & Similarity)"]
        E2["ragas_eval.py (RAGAS-Style Proxy Scores)"]
        INF["logger.py, metrics.py, security.py"]
    end

    UI --> Agents
    UI --> INF
    Agents --> RET1
    RET1 --> RET2
    RET2 --> GEN1
    GEN1 -.->|"No key / API error"| GEN2
    I1 --> I2 --> I3 --> RET1
    GEN1 --> E2
    GEN2 --> E2
    E1 --> U2
    E2 --> U2
    INF --> U3
```

## Subpackage Responsibilities
- **`core/infra/`**: Logging (`logger.py`), in-process metrics (`metrics.py`), and PDF/input/HTML security (`security.py`).
- **`core/ingestion/`**: `pdfplumber` extraction with 500-page enforcement (`pdf_processor.py`), local MiniLM embeddings (`embedder.py`), and ChromaDB CRUD (`vector_store.py`).
- **`core/rag/`**: Dense + BM25 + RRF (`k=60`) retrieval (`retriever.py`), cross-encoder re-ranking with RRF fallback (`reranker.py`), and Google Gemini (`google-genai`) synthesis with passage-only offline fallback (`llm_handler.py`).
- **`core/agents/`**: Role-prompted single-model agents (`plugins.py`), slash-command router with follow-up augmentation (`query_router.py`), and the 7-stage evidence-grounded `/workflow` intelligence agent (`workflow/`): intent classification -> multi-query planning -> section-aware hybrid retrieval (`0.55*hybrid + 0.25*section + 0.10*coverage + 0.10*context`) with neighbor expansion -> structured JSON extraction -> directed graph builder & validator (bounded 2-retry self-correction) -> deterministic Python-to-Mermaid.js rendering -> interactive Streamlit card with SVG/PNG/MMD/JSON downloads and cached follow-ups.
- **`core/evaluation/`**: Heuristic paper analytics (`analytics.py`) and RAGAS-style proxy metrics (`ragas_eval.py`).
- **`memory/`**: Bounded 5-turn sliding-window conversation history (`conversation.py`) and per-paper validated workflow JSON cache (`workflow_cache.py`).
- **`core/engine.py`**: High-level facade for `ingest_paper`, `delete_paper`, and `clear_database` (keeps BM25 cache synchronized).

## Attribution
Hybrid BM25 + dense retrieval + cross-encoder re-ranking design inspired by `https://github.com/abh2050/hybrid_rag_with_bm25_reranker`.
