# ResearchRadar — End-to-End Workflow

## 1. Upload-Time Ingestion Flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as app.py
    participant Sec as core/infra/security.py
    participant Eng as core/engine.py
    participant PDF as core/ingestion/pdf_processor.py
    participant Emb as core/ingestion/embedder.py
    participant DB as core/ingestion/vector_store.py
    participant Ret as core/rag/retriever.py

    User->>UI: Upload PDF file
    UI->>Sec: sanitize_filename + validate_pdf_upload (ext, <=50MB, %PDF-)
    UI->>Eng: ingest_paper(tmp_path, paper_name)
    Eng->>PDF: extract_pdf (enforces <=500 pages)
    PDF->>PDF: detect_section (per page) + chunk_document (1000 chars, <=150 overlap)
    Eng->>Emb: embed_texts (all-MiniLM-L6-v2, 384-d)
    Eng->>DB: upsert_chunks (ChromaDB HNSW cosine)
    Eng->>Ret: clear_bm25_cache()
    UI-->>User: Displays indexed paper and chunk count
```

## 2. Query & Synthesis Flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as app.py
    participant Mem as memory/conversation.py
    participant Router as core/agents/query_router.py
    participant Ret as core/rag/retriever.py
    participant RR as core/rag/reranker.py
    participant LLM as core/rag/llm_handler.py
    participant Eval as core/evaluation/ragas_eval.py

    User->>UI: Enter query or slash command
    UI->>Mem: get_history_prompt() & get_last_user_query()
    UI->>Router: parse_and_route_query(q, filter, papers, history, prev_query)
    Router->>Ret: hybrid_search(augmented_query)
    Ret->>Ret: Dense ChromaDB + BM25Okapi -> RRF (k=60)
    Ret->>RR: rerank_candidates(query, fused_candidates)
    RR-->>Ret: Cross-encoder scores (or RRF order if unavailable)
    Router->>LLM: generate_llm_response(system_prompt, user_prompt, chunks, history)
    alt Valid GEMINI_API_KEY
        LLM-->>Router: Google Gemini response (gemini-3.5-flash-lite)
    else Key missing or API error
        LLM-->>Router: Offline fallback (retrieved passages only)
    end
    Router->>Eval: evaluate_rag_response(q, content, chunks)
    UI->>Mem: add_turn(q, content, agent)
    UI-->>User: Renders answer, citations, diagram (if any) & proxy scores
```
