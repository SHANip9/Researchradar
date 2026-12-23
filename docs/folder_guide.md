# ResearchRadar — Folder Guide

```text
Researchradar/
├── app.py                        # Streamlit UI (Library sidebar + Research/Analysis/Evals/Health tabs + Evidence Panel)
├── requirements.txt              # Python dependencies (google-genai, streamlit, etc.)
├── .env.example                  # Environment template (GEMINI_API_KEY, GEMINI_MODEL)
├── .streamlit/
│   └── config.toml               # Dark theme & maxUploadSize = 50 MB
├── core/
│   ├── __init__.py               # Public exports
│   ├── config.py                 # Centralized settings & Gemini key helper
│   ├── engine.py                 # Ingestion facade (delete-before-upsert) & BM25 cache invalidation
│   ├── theme.py                  # Unified 60-30-10 color-theory palette tokens
│   ├── ui.py                     # Cohesive dark-theme stylesheet using shared tokens
│   ├── infra/
│   │   ├── logger.py             # Structured logging & @timed decorator
│   │   ├── metrics.py            # Request counts, errors, uptime & avg latencies
│   │   └── security.py           # PDF checks, 500-page limit, sanitization
│   ├── ingestion/
│   │   ├── pdf_processor.py      # pdfplumber extraction, line-by-line heading detection, section-aligned chunking
│   │   ├── embedder.py           # all-MiniLM-L6-v2 singleton encoder
│   │   └── vector_store.py       # Thread-safe ChromaDB CRUD (optional include_embeddings)
│   ├── rag/
│   │   ├── retriever.py          # Dense + cached BM25 (with chunks) + Reciprocal Rank Fusion (k=60)
│   │   ├── reranker.py           # ms-marco-TinyBERT-L-2-v2 cross-encoder (RRF fallback)
│   │   └── llm_handler.py        # Google Gemini streaming & sync API + offline fallback
│   ├── agents/
│   │   ├── plugins.py            # Role prompts (/debate, /compare, /summarize, /predict)
│   │   ├── query_router.py       # Command routing, stripped eval_query, <=3-word follow-up rule
│   │   └── workflow/             # 7-stage evidence-grounded /workflow intelligence agent
│   │       ├── agent.py          # Orchestrator, progress callbacks & bounded 2-retry loop
│   │       ├── intent_classifier.py
│   │       ├── query_planner.py
│   │       ├── section_ranker.py
│   │       ├── context_builder.py
│   │       ├── information_extractor.py
│   │       ├── graph_builder.py
│   │       ├── evidence_verifier.py
│   │       ├── graph_validator.py
│   │       ├── mermaid_generator.py
│   │       ├── renderer.py       # Interactive card, clickable node evidence buttons & exports
│   │       ├── schemas.py
│   │       └── prompts.py
│   └── evaluation/
│       ├── analytics.py          # Heuristic tone, rigor, section, concept & similarity metrics
│       └── ragas_eval.py         # On-demand RAGAS-style proxy metrics (per-session tracker support)
├── memory/
│   ├── conversation.py           # Last-5-turn sliding-window memory (500 chars/answer)
│   └── workflow_cache.py         # Per-paper validated workflow JSON cache
├── tests/
│   ├── test_pipeline.py          # Core unit & integration tests
│   └── test_workflow_agent.py    # 7-stage /workflow agent unit tests
├── docs/
│   ├── architecture.md
│   ├── folder_guide.md
│   └── workflow.md
└── data/
    ├── chroma_db/                # Persistent ChromaDB index (git-ignored, shared locally)
    ├── claims/
    └── exports/
```
