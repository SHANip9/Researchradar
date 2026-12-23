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
    PDF->>PDF: Line-by-line heading detection + new chunk per heading (1000/150 overlap within section)
    Eng->>Emb: embed_texts (all-MiniLM-L6-v2, 384-d via @st.cache_resource)
    Eng->>DB: delete_by_paper(paper_name) (after new chunks & embeddings succeed)
    Eng->>DB: upsert_chunks (ChromaDB HNSW cosine)
    Eng->>Ret: clear_bm25_cache()
    UI-->>User: Displays indexed paper and chunk count
```

## 2. Query, Streaming & On-Demand Evaluation Flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as app.py
    participant Mem as memory/conversation.py
    participant Router as core/agents/query_router.py
    participant WF as core/agents/workflow/agent.py
    participant Ret as core/rag/retriever.py
    participant RR as core/rag/reranker.py
    participant LLM as core/rag/llm_handler.py
    participant Eval as core/evaluation/ragas_eval.py

    User->>UI: Enter query or click command button
    UI->>Mem: get_history_prompt() & get_last_user_query()
    alt Plain Q&A
        UI->>Ret: hybrid_search(augmented_query if <=3 words or referential)
        Ret->>Ret: Dense ChromaDB + cached BM25 (with chunks) -> RRF (k=60)
        Ret->>RR: rerank_candidates(query, fused_candidates)
        UI->>LLM: stream_llm_response(...) -> st.write_stream
    else /workflow command
        UI->>Router: parse_and_route_query(..., progress_callback)
        Router->>WF: WorkflowAgent.run(...) with live st.status updates
        WF-->>UI: Validated graph, Mermaid diagram, clickable node evidence
    else /debate, /compare, /summarize, /predict
        UI->>Router: parse_and_route_query(..., eval_tracker=session_tracker, run_eval=auto_eval)
        Router->>Ret: hybrid_search(...)
        Router->>LLM: generate_llm_response(...)
    end
    opt User clicks "Run proxy eval" or Auto-eval enabled
        UI->>Eval: evaluate_rag_response(stripped_eval_query, content, chunks, tracker=session_tracker)
        Eval-->>UI: Updates session-scoped Evals tab & scorecard
    end
    UI->>Mem: add_turn(q, content, agent)
    UI-->>User: Citations & workflow node buttons open passages in Evidence Panel
```
