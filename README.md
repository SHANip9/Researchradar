# ResearchRadar

**A Hybrid Retrieval-Augmented Generation (RAG) Platform for Research Paper Analysis, Debate, and Evaluation**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5%2B-FF6F00?style=flat-square)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-3b82f6?style=flat-square)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%203.5%20Flash--Lite-4285F4?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

---

## Overview

ResearchRadar is a locally run Streamlit web application for indexing, searching, analyzing, and questioning research PDFs. Embeddings, vector storage, BM25 keyword indexing, and cross-encoder re-ranking run locally on the user's machine.

> **Privacy note:** When a valid `GEMINI_API_KEY` is configured, **retrieved passages and recent conversation turns are sent to the Google Gemini API** to generate answers. No third-party free inference service is used. Without an API key (or if the API call fails), offline fallback mode displays only the retrieved passages locally with no language-model reasoning.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| **Validated PDF Ingestion** | Checks `.pdf` extension, `%PDF-` header bytes, non-empty size, `MAX_PDF_SIZE_MB` (default 50 MB), and `MAX_PDF_PAGES` (default 500 pages). |
| **Hybrid Retrieval + RRF** | Dense cosine search (`all-MiniLM-L6-v2` + ChromaDB HNSW) and sparse `BM25Okapi` search merged via **Reciprocal Rank Fusion** (`k = 60`). |
| **Cross-Encoder Re-ranking** | Re-scores fused candidates using `cross-encoder/ms-marco-TinyBERT-L-2-v2`. Falls back to the RRF fusion order if unavailable. |
| **Role-Prompted Agents** | Single Google Gemini model (`gemini-3.5-flash-lite`, with fallback to `gemini-3.8-flash` / `gemini-3.5-flash` / `gemini-3.1-flash-lite`) invoked with role-specific prompts for `/debate`, `/compare`, `/summarize`, `/predict`, and default Q&A. |
| **Multi-Stage `/workflow` Agent** | 7-stage evidence-grounded workflow engine: LLM intent classifier (9 intents), parallel multi-query decomposition, section-aware hybrid re-ranking + neighbor expansion, structured JSON extraction, directed graph builder & validator (bounded 2-retry self-correction), deterministic Python → Mermaid.js renderer (`Overview`/`Detailed`/`Evidence`/`JSON` tabs, `.mmd`/`.json`/`.svg`/`.png` downloads, fullscreen), and cached follow-ups (`simplify`, `expand`, `explain node N4`). |
| **Conversation Memory** | Sliding window keeps the last 5 turns (answers truncated to 500 chars), sends history to Gemini, and augments short/referential follow-up queries for retrieval. |
| **Paper Analysis Dashboard** | Heuristic tone distribution, section volume breakdown, reading-order tone trajectory, hedging/overclaiming/limitation/baseline counts, domain terms, session inquiry tracking, and cross-paper cosine similarity heatmap. |
| **RAGAS-Style Proxy Evaluation** | Local monitoring metrics (proxy faithfulness, answer relevance, context precision, context recall) with claim-level overlap tables. |
| **System Health** | Tracks operation counts, error rate, uptime, and average latency per operation. |
| **Offline Fallback Mode** | Returns only retrieved passages with paper/page/section citations when the Gemini API is unavailable. No fabricated metrics or synthetic diagrams. |

---

## Repository Structure

```text
Researchradar/
├── app.py                        # Streamlit UI (Research Chat, Paper Analysis, System Health)
├── requirements.txt              # Dependencies (google-genai, streamlit, chromadb, etc.)
├── .env.example                  # Environment configuration template
├── .streamlit/
│   └── config.toml               # Dark theme & maxUploadSize = 50 MB
│
├── core/
│   ├── __init__.py               # Public package exports
│   ├── config.py                 # Centralized settings & Gemini API key helper
│   ├── engine.py                 # Ingestion & database management facade
│   ├── ui.py                     # Minimal dark-theme CSS
│   │
│   ├── infra/                    # Cross-cutting infrastructure
│   │   ├── __init__.py
│   │   ├── logger.py             # Structured logging & @timed decorator
│   │   ├── metrics.py            # Operation latency, error rate & uptime collector
│   │   └── security.py           # PDF validation, 500-page limit, filename/input/HTML sanitization
│   │
│   ├── ingestion/                # Document ingestion & storage
│   │   ├── __init__.py
│   │   ├── pdf_processor.py      # pdfplumber extraction, heuristic sections, 1000/150 overlap
│   │   ├── embedder.py           # all-MiniLM-L6-v2 singleton encoder (384-d)
│   │   └── vector_store.py       # ChromaDB PersistentClient CRUD
│   │
│   ├── rag/                      # Hybrid retrieval & Gemini generation
│   │   ├── __init__.py
│   │   ├── retriever.py          # Dense ChromaDB + BM25Okapi + Reciprocal Rank Fusion (k=60)
│   │   ├── reranker.py           # ms-marco-TinyBERT-L-2-v2 cross-encoder (RRF fallback)
│   │   └── llm_handler.py        # Google Gemini API (google-genai) + passage-only offline fallback
│   │
│   ├── agents/                   # Role-prompted agents & routing
│   │   ├── __init__.py
│   │   ├── plugins.py            # Debate, Comparison, Summary, Prediction agents
│   │   ├── query_router.py       # Slash-command router, paper detection & follow-up augmentation
│   │   └── workflow/             # 7-stage evidence-grounded /workflow intelligence agent
│   │       ├── __init__.py
│   │       ├── agent.py          # Orchestrator + bounded 2-retry repair loop
│   │       ├── intent_classifier.py
│   │       ├── query_planner.py
│   │       ├── section_ranker.py
│   │       ├── context_builder.py
│   │       ├── information_extractor.py
│   │       ├── graph_builder.py
│   │       ├── evidence_verifier.py
│   │       ├── graph_validator.py
│   │       ├── mermaid_generator.py
│   │       ├── renderer.py       # Interactive Overview/Detailed/Evidence/JSON Streamlit UI
│   │       ├── schemas.py
│   │       └── prompts.py
│   │
│   └── evaluation/               # Paper analytics & RAGAS-style evaluation
│       ├── __init__.py
│       ├── analytics.py          # Heuristic tone, rigor, section, concept & similarity metrics
│       └── ragas_eval.py         # RAGAS-style proxy evaluation & session tracker
│
├── memory/
│   ├── __init__.py
│   ├── conversation.py           # Sliding-window memory (last 5 turns, 500 chars/answer)
│   └── workflow_cache.py         # Per-paper validated workflow JSON cache for follow-ups
│
├── tests/
│   ├── test_pipeline.py          # Unit & integration tests
│   └── test_workflow_agent.py    # 7-stage /workflow agent tests
│
├── docs/
│   ├── architecture.md
│   ├── folder_guide.md
│   └── workflow.md
│
└── data/
    ├── chroma_db/                # Persistent ChromaDB index (git-ignored)
    ├── claims/
    └── exports/
```

---

## Quick Start

```bash
git clone https://github.com/SHANip9/Researchradar.git
cd Researchradar

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your Google Gemini API key (default model: `gemini-3.5-flash-lite`):

```env
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODELS=gemini-3.8-flash,gemini-3.5-flash,gemini-3.1-flash-lite
GEMINI_USE_VERTEXAI=false
```

Run the app:

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

### Slash Commands

| Command | Purpose |
| :--- | :--- |
| `/debate <your stance>` | Argues the opposite stance using retrieved paper passages |
| `/compare <A vs B>` | Contrasts methods, results, and trade-offs across topics or papers |
| `/workflow <aspect>` | Reconstructs pipeline as a Mermaid flowchart and extracts reported tables |
| `/summarize [paper]` | Produces a structured summary of the paper |
| `/predict <topic>` | Discusses documented limitations and plausible 3–5 year directions |
| *Plain question* | Grounded Q&A with paper-and-page citations |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## RAGAS-Style Proxy Evaluation

- **Faithfulness (proxy):** `0.65 * cross_encoder_relevance + 0.35 * word_overlap` per extracted claim (`word_overlap` alone if cross-encoder unavailable). Scores `>= 0.70` count as `1.0`, `>= 0.45` as `0.75`, otherwise `0.0`.
- **Answer Relevance (proxy):** Embedding cosine similarity + cross-encoder relevance (when available) scaled by a short-answer length factor.
- **Context Precision (proxy):** Average precision (`AP@K`) over retrieved chunks meeting relevance thresholds.
- **Context Recall (proxy):** Share of discriminative query keywords found in the retrieved passages.
- **Composite Score (0–100):** `100 * (0.35 * faithfulness + 0.25 * answer_relevance + 0.25 * context_precision + 0.15 * context_recall)`.
- **Limitation:** These are reference-free monitoring proxies, not a human-labelled benchmark. The cross-encoder measures relevance, not logical entailment.

---

## Limitations

- Only PDFs containing an extractable text layer are supported (scanned PDFs require OCR).
- Multi-column reading order and inter-word spacing from `pdfplumber` are not guaranteed on tightly typeset PDFs.
- Embedded PDF architecture figures are not parsed visually (text-only extraction; multimodal figure extraction is future work). The `/workflow` agent flags referenced figures when detected in text.
- Section labels are heuristic and applied once per page.
- Dashboard indicators (tone, objectivity, rigor, composite score) are heuristic reading aids, not expert judgements.
- Full answer generation requires internet access and a valid `GEMINI_API_KEY`.
- Offline mode displays retrieved passages only and does not perform language-model reasoning.
- Single-user local prototype; formal quantitative benchmarking (`Hit@k`, `MRR`, citation accuracy) is future work.

---

## References & Attribution

- Hybrid BM25 + dense retrieval + cross-encoder re-ranking architecture inspired by [`abh2050/hybrid_rag_with_bm25_reranker`](https://github.com/abh2050/hybrid_rag_with_bm25_reranker).
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*.
- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
- Nogueira & Cho (2019), *Passage Re-ranking with BERT*.
- Es et al. (2023), *RAGAS: Automated Evaluation of Retrieval Augmented Generation*.

---

## License

MIT License — see [LICENSE](LICENSE).
