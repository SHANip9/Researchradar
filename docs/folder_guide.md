# ResearchRadar — Folder Guide

```text
Researchradar/
├── app.py                        # Streamlit UI entrypoint
├── requirements.txt              # Python dependencies (google-genai, streamlit, etc.)
├── .env.example                  # Environment template (GEMINI_API_KEY, GEMINI_MODEL)
├── .streamlit/
│   └── config.toml               # Dark theme & maxUploadSize = 50 MB
├── core/
│   ├── __init__.py               # Public exports
│   ├── config.py                 # Centralized settings & Gemini key helper
│   ├── engine.py                 # Ingestion facade & BM25 cache invalidation
│   ├── ui.py                     # Minimal dark-theme stylesheet
│   ├── infra/
│   │   ├── logger.py             # Structured logging & @timed decorator
│   │   ├── metrics.py            # Request counts, errors, uptime & avg latencies
│   │   └── security.py           # PDF checks, 500-page limit, sanitization
│   ├── ingestion/
│   │   ├── pdf_processor.py      # pdfplumber extraction, heuristic sections, 1000/150 overlap
│   │   ├── embedder.py           # all-MiniLM-L6-v2 singleton encoder
│   │   └── vector_store.py       # ChromaDB PersistentClient CRUD
│   ├── rag/
│   │   ├── retriever.py          # Dense + BM25 + Reciprocal Rank Fusion (k=60)
│   │   ├── reranker.py           # ms-marco-TinyBERT-L-2-v2 cross-encoder (RRF fallback)
│   │   └── llm_handler.py        # Google Gemini API & passage-only offline fallback
│   ├── agents/
│   │   ├── plugins.py            # Role prompts (/debate, /compare, /summarize, /predict)
│   │   ├── query_router.py       # Command routing, paper detection & follow-up augmentation
│   │   └── workflow/             # 7-stage evidence-grounded /workflow intelligence agent
│   │       ├── agent.py          # Orchestrator & bounded 2-retry self-correction loop
│   │       ├── intent_classifier.py
│   │       ├── query_planner.py
│   │       ├── section_ranker.py
│   │       ├── context_builder.py
│   │       ├── information_extractor.py
│   │       ├── graph_builder.py
│   │       ├── evidence_verifier.py
│   │       ├── graph_validator.py
│   │       ├── mermaid_generator.py
│   │       ├── renderer.py       # Interactive Streamlit card & SVG/PNG/MMD/JSON downloads
│   │       ├── schemas.py
│   │       └── prompts.py
│   └── evaluation/
│       ├── analytics.py          # Heuristic tone, rigor, section, concept & similarity metrics
│       └── ragas_eval.py         # RAGAS-style proxy metrics & session tracker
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
    ├── chroma_db/                # Persistent ChromaDB index (git-ignored)
    ├── claims/
    └── exports/
```
