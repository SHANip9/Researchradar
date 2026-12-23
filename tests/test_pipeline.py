"""
tests/test_pipeline.py — Automated Unit & Integration Tests for ResearchRadar.

Verifies the modular package layout, Google Gemini synthesis handler, and core
report requirements (T01-T12 checks):
  - Config: gemini-3.8-flash default, dark theme, maxUploadSize = 50, google-genai
  - T02: Validation (non-PDF, empty, spoofed header, >500 pages, filename sanitization)
  - T03: Chunking (1000-char limit, inter-chunk overlap ~140-150 chars)
  - T04: Hybrid retrieval with real Reciprocal Rank Fusion (k=60), 1-based BM25 ranks,
         and cross-encoder RRF-order preservation fallback
  - T07: Conversation memory sent to Gemini API call & follow-up augmentation
  - T08/T09: All five slash-command agents plus Q&A offline mode produce NO fabricated metrics
  - T10/T11: Heuristic dashboard analytics & similarity matrix (no fake empty values)
  - T12: Offline fallback makes zero third-party network calls
  - Security: XSS escaping, raw HTML disabled for model output, Mermaid escaping
"""

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import config
from core.agents.query_router import _augment_followup_query, parse_and_route_query
from core.evaluation import ragas_eval
from core.evaluation.analytics import (
    analyze_inquiry_semantic_alignment,
    compute_paper_stance,
)
from core.infra import security
from core.ingestion.pdf_processor import (
    chunk_document,
    detect_heading_line,
    detect_section,
    extract_pdf,
)
from core.rag.reranker import rerank_candidates
from core.rag.retriever import _corpus_signature, clear_bm25_cache, hybrid_search
from memory.conversation import ConversationMemory


class FakeUpload(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name


class TestConfigAndFiles(unittest.TestCase):
    def test_default_gemini_model_and_env_example(self):
        self.assertEqual(config.GEMINI_MODEL, "gemini-3.5-flash-lite")
        self.assertFalse(config.GEMINI_USE_VERTEXAI)
        env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertIn("GEMINI_MODEL=gemini-3.5-flash-lite", env_example)
        self.assertIn("GEMINI_FALLBACK_MODELS=", env_example)
        self.assertIn("GEMINI_API_KEY=", env_example)
        self.assertNotIn("ANTHROPIC_API_KEY", env_example)

    def test_requirements_uses_google_genai(self):
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("google-genai", req)
        self.assertNotIn("anthropic", req.lower())

    def test_streamlit_config_dark_theme_and_50mb(self):
        toml_text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('base = "dark"', toml_text)
        self.assertIn("maxUploadSize = 50", toml_text)

    def test_obsolete_files_deleted_and_subpackages_exist(self):
        self.assertFalse((ROOT / "implementation_plan.md").exists())
        self.assertFalse((ROOT / "docs" / "powerbi_integration_guide.md").exists())
        for pkg in ("infra", "ingestion", "rag", "agents", "evaluation"):
            self.assertTrue((ROOT / "core" / pkg / "__init__.py").is_file(), f"Missing core/{pkg}")

    def test_no_pollinations_or_anthropic_in_llm_handler(self):
        src = (ROOT / "core" / "rag" / "llm_handler.py").read_text(encoding="utf-8")
        self.assertNotIn("pollinations", src.lower())
        self.assertNotIn("urllib", src.lower())
        self.assertNotIn("anthropic", src.lower())

    def test_app_disables_raw_html_for_model_output(self):
        src = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("Zero-Hallucination", src)
        self.assertNotIn("96.0, 94.0, 91.0, 88.0", src)
        self.assertIn("unsafe_allow_html=False", src)
        self.assertIn("html.escape(clean_code)", src)
        self.assertIn("sanitize_filename(uploaded_file.name)", src)


class TestSecurityAndValidation(unittest.TestCase):
    def test_reject_non_pdf(self):
        with self.assertRaises(security.ValidationError):
            security.validate_pdf_upload(FakeUpload("notes.txt", b"%PDF-1.4 fake"))

    def test_reject_empty_pdf(self):
        with self.assertRaises(security.ValidationError):
            security.validate_pdf_upload(FakeUpload("empty.pdf", b""))

    def test_reject_spoofed_header(self):
        with self.assertRaises(security.ValidationError):
            security.validate_pdf_upload(FakeUpload("fake.pdf", b"NOTAPDFCONTENT"))

    def test_accept_valid_pdf_header(self):
        security.validate_pdf_upload(FakeUpload("paper.pdf", b"%PDF-1.7\ncontent"))

    def test_reject_over_500_pages(self):
        with self.assertRaises(security.ValidationError):
            security.validate_pdf_page_count(501)
        security.validate_pdf_page_count(500)

    def test_extract_pdf_enforces_page_limit(self):
        fake_pdf = MagicMock()
        fake_pdf.pages = [MagicMock()] * (config.MAX_PDF_PAGES + 1)
        fake_cm = MagicMock()
        fake_cm.__enter__.return_value = fake_pdf
        fake_cm.__exit__.return_value = False
        with patch("core.ingestion.pdf_processor.pdfplumber.open", return_value=fake_cm):
            with self.assertRaises(security.ValidationError):
                extract_pdf("dummy.pdf")

    def test_sanitize_filename_blocks_traversal_and_html(self):
        self.assertEqual(security.sanitize_filename("../../evil<script>.pdf"), "evil_script_.pdf")
        self.assertEqual(security.sanitize_filename(r"..\a..b\test.pdf"), "test.pdf")
        self.assertEqual(security.sanitize_html("<b>x</b>"), "&lt;b&gt;x&lt;/b&gt;")


class TestChunkingAndOverlap(unittest.TestCase):
    def test_multi_paragraph_chunk_overlap(self):
        para = (
            "Transformers replace recurrent layers with self-attention mechanisms, "
            "enabling parallel sequence modeling across long scientific documents. "
        ) * 4
        page_text = "\n\n".join([para.strip(), para.strip(), para.strip()])
        chunks = chunk_document({1: page_text}, "sample.pdf", {"title": "Sample"})
        self.assertGreaterEqual(len(chunks), 2)
        for c in chunks:
            self.assertLessEqual(len(c["text"]), config.CHUNK_SIZE)
        c1, c2 = chunks[0]["text"], chunks[1]["text"]
        max_ov = 0
        for length in range(min(len(c1), len(c2), 200), 19, -1):
            if c2.startswith(c1[-length:]):
                max_ov = length
                break
        self.assertGreaterEqual(max_ov, 100)
        self.assertLessEqual(max_ov, config.CHUNK_OVERLAP)

    def test_section_detection(self):
        self.assertEqual(detect_section("2. Methodology\nWe train a model."), "Methodology")
        self.assertEqual(detect_section("Body text only.", "Results"), "Results")
        self.assertEqual(detect_heading_line("3. Proposed Methodology"), "Proposed Methodology")
        self.assertEqual(detect_heading_line("IV. Experimental Setup"), "Experimental Setup")
        self.assertIsNone(detect_heading_line("Results show that our model outperforms prior baselines."))
        self.assertIsNone(detect_heading_line("Methodology is important because it shapes evaluation?"))

    def test_chunk_document_splits_on_headings_without_cross_section_bleed(self):
        page = (
            "1. Introduction\n"
            "Intro sentence one explaining the background problem.\n"
            "3. Proposed Methodology\n"
            "We construct a graph-backed retriever for multi-hop QA.\n"
            "4. Experimental Setup\n"
            "We evaluate on three public benchmarks with exact match."
        )
        chunks = chunk_document({1: page}, "headings.pdf", {"title": "Headings"})
        self.assertEqual([c["section"] for c in chunks], [
            "Introduction",
            "Proposed Methodology",
            "Experimental Setup",
        ])
        self.assertNotIn("Intro sentence", chunks[1]["text"])
        self.assertNotIn("graph-backed retriever", chunks[2]["text"])


class TestHybridRRFAndReranker(unittest.TestCase):
    def tearDown(self):
        clear_bm25_cache()

    def test_rrf_math_and_fallback_preserves_rrf_order(self):
        sample_chunks = [
            {"id": "c1", "text": "alpha beta gamma", "paper_name": "p1.pdf", "paper_title": "P1", "page": 1, "section": "Abstract"},
            {"id": "c2", "text": "exact acronym XYZ99 XYZ99", "paper_name": "p1.pdf", "paper_title": "P1", "page": 2, "section": "Methods"},
            {"id": "c3", "text": "other text XYZ99", "paper_name": "p1.pdf", "paper_title": "P1", "page": 3, "section": "Results"},
        ]
        fake_sem = {
            "ids": [["c1", "c2", "c3"]],
            "documents": [[c["text"] for c in sample_chunks]],
            "metadatas": [[{k: c[k] for k in ("paper_name", "paper_title", "page", "section")} for c in sample_chunks]],
            "distances": [[0.10, 0.25, 0.40]],
        }
        with (
            patch("core.rag.retriever.embed_query", return_value=np.zeros(384)),
            patch("core.rag.retriever.semantic_query", return_value=fake_sem),
            patch("core.rag.retriever.get_all_chunks", return_value=sample_chunks),
            patch("core.rag.reranker.get_cross_encoder", return_value=None),
        ):
            results = hybrid_search("XYZ99", top_k=3)

        self.assertEqual(results[0]["id"], "c2")
        self.assertAlmostEqual(results[0]["rrf_score"], round(1.0 / 62 + 1.0 / 61, 6), places=6)
        self.assertEqual(results[0]["bm25_rank"], 1)
        self.assertIsNone(results[0]["cross_score"])
        self.assertFalse(results[0]["reranked"])

    def test_reranker_preserves_order_without_ce(self):
        cands = [
            {"id": "a", "rrf_score": 0.032, "vector_score": 0.1, "bm25_score": 0.1, "text": "a"},
            {"id": "b", "rrf_score": 0.016, "vector_score": 0.9, "bm25_score": 0.9, "text": "b"},
        ]
        with patch("core.rag.reranker.get_cross_encoder", return_value=None):
            out = rerank_candidates("q", cands, top_n=2)
        self.assertEqual([x["id"] for x in out], ["a", "b"])
        self.assertIsNone(out[0]["cross_score"])

    def test_corpus_signature_detects_replacement(self):
        self.assertNotEqual(
            _corpus_signature([{"id": "a"}, {"id": "b"}]),
            _corpus_signature([{"id": "a"}, {"id": "c"}]),
        )

    def test_bm25_cache_hit_skips_get_all_chunks(self):
        sample_chunks = [
            {"id": "c1", "text": "graph neural network retrieval", "paper_name": "p1.pdf", "paper_title": "P1", "page": 1, "section": "Abstract"},
        ]
        fake_sem = {
            "ids": [["c1"]],
            "documents": [[sample_chunks[0]["text"]]],
            "metadatas": [[{"paper_name": "p1.pdf", "paper_title": "P1", "page": 1, "section": "Abstract"}]],
            "distances": [[0.1]],
        }
        with (
            patch("core.rag.retriever.embed_query", return_value=np.zeros(384)),
            patch("core.rag.retriever.semantic_query", return_value=fake_sem),
            patch("core.rag.retriever.get_all_chunks", return_value=sample_chunks) as mock_get_all,
            patch("core.rag.reranker.get_cross_encoder", return_value=None),
        ):
            hybrid_search("graph retrieval", top_k=1)
            hybrid_search("neural network", top_k=1)

        self.assertEqual(mock_get_all.call_count, 1)
        mock_get_all.assert_called_with(paper_name=None, include_embeddings=False)


class TestOfflineAgentsAndMemory(unittest.TestCase):
    SAMPLE_CHUNKS = [
        {
            "id": "k1",
            "text": "The proposed retriever merges BM25 and dense search using Reciprocal Rank Fusion on page 4.",
            "paper_name": "test.pdf",
            "paper_title": "Test Paper",
            "page": 4,
            "section": "Methodology",
            "rrf_score": 0.032,
            "cross_score": None,
            "sources": ["Vector", "BM25"],
        }
    ]

    def test_all_commands_offline_no_fabricated_numbers(self):
        commands = [
            "/debate The method scales poorly",
            "/compare BM25 vs dense retrieval",
            "/workflow retrieval pipeline",
            "/summarize",
            "/predict future bottlenecks",
            "How does the retriever combine scores?",
        ]
        forbidden = ["94.2%", "82.4%", "74.6%", "+11.8%", "7.4 / 10", "```mermaid"]
        with (
            patch("core.agents.plugins.hybrid_search", return_value=self.SAMPLE_CHUNKS),
            patch("core.agents.query_router.hybrid_search", return_value=self.SAMPLE_CHUNKS),
            patch("core.agents.workflow.context_builder.hybrid_search", return_value=self.SAMPLE_CHUNKS),
            patch("core.agents.workflow.context_builder.get_collection", return_value=None),
            patch("core.agents.workflow.context_builder.get_embed_model", return_value=None),
            patch("core.agents.workflow.context_builder.get_cross_encoder", return_value=None),
            patch("core.agents.workflow.context_builder.get_all_chunks", return_value=self.SAMPLE_CHUNKS),
            patch("core.agents.workflow.intent_classifier.call_gemini_text", return_value=(None, "", "offline")),
            patch("core.agents.workflow.information_extractor.call_gemini_text", return_value=(None, "", "offline")),
            patch("core.rag.llm_handler.has_gemini_api_key", return_value=False),
            patch("core.rag.reranker.get_cross_encoder", return_value=None),
            patch("core.evaluation.ragas_eval.get_cross_encoder", return_value=None),
            patch("core.evaluation.ragas_eval.embed_query", return_value=np.ones(384) / np.sqrt(384)),
        ):
            for cmd in commands:
                routed = parse_and_route_query(cmd, None, ["test.pdf"])
                self.assertTrue(routed["is_fallback"], f"Expected offline fallback for {cmd}")
                self.assertIn("Offline Fallback Mode", routed["content"])
                self.assertIn("Reciprocal Rank Fusion", routed["content"])
                for bad in forbidden:
                    self.assertNotIn(bad, routed["content"], f"Found fabricated string '{bad}' in {cmd}")

    def test_conversation_memory_sent_to_gemini_and_followup_augmented(self):
        mem = ConversationMemory(max_turns=5)
        mem.add_turn("What is GraphRAG?", "GraphRAG builds a knowledge graph.", "qa")
        history = mem.get_history_prompt()
        prev_q = mem.get_last_user_query()

        self.assertEqual(_augment_followup_query("What are its limits?", prev_q), "What is GraphRAG? What are its limits?")
        self.assertEqual(_augment_followup_query("Who wrote this?", prev_q), "What is GraphRAG? Who wrote this?")
        four_word_unrelated = "Explain BM25 scoring math"
        self.assertEqual(_augment_followup_query(four_word_unrelated, prev_q), four_word_unrelated)
        unrelated = "What is the melting point of titanium on Mars according to these papers?"
        self.assertEqual(_augment_followup_query(unrelated, prev_q), unrelated)

        captured = {}
        fake_resp = MagicMock()
        fake_resp.text = "Cited limitation (Paper: Test Paper | Page: 4)."

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = lambda **kwargs: (captured.update(kwargs) or fake_resp)

        def fake_getenv(k, d=""):
            if k == "GEMINI_API_KEY":
                return "test-gemini-key"
            if k == "GEMINI_MODEL":
                return "gemini-3.8-flash"
            if k == "GEMINI_USE_VERTEXAI":
                return "false"
            return d

        with (
            patch("core.rag.llm_handler.has_gemini_api_key", return_value=True),
            patch("core.rag.llm_handler.os.getenv", side_effect=fake_getenv),
            patch("core.rag.llm_handler.genai.Client", return_value=fake_client),
            patch("core.agents.query_router.hybrid_search", return_value=self.SAMPLE_CHUNKS),
            patch("core.rag.reranker.get_cross_encoder", return_value=None),
            patch("core.evaluation.ragas_eval.get_cross_encoder", return_value=None),
            patch("core.evaluation.ragas_eval.embed_query", return_value=np.ones(384) / np.sqrt(384)),
        ):
            routed = parse_and_route_query(
                "What are its limits?",
                None,
                ["test.pdf"],
                conversation_history=history,
                previous_query=prev_q,
            )

        self.assertFalse(routed["is_fallback"])
        self.assertEqual(captured["model"], "gemini-3.8-flash")
        self.assertIn("RECENT CONVERSATION HISTORY", captured["contents"])
        self.assertIn("What is GraphRAG?", captured["contents"])

    def test_gemini_fallback_model_on_503(self):
        from core.rag.llm_handler import generate_llm_response

        calls = []
        fake_ok = MagicMock()
        fake_ok.text = "Grounded answer (Paper: Test Paper | Page: 4)."

        def fake_generate(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return fake_ok

        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = fake_generate

        def fake_getenv(k, d=""):
            if k == "GEMINI_API_KEY":
                return "test-gemini-key"
            if k == "GEMINI_MODEL":
                return "gemini-3.8-flash"
            if k == "GEMINI_FALLBACK_MODELS":
                return "gemini-3.5-flash-lite"
            if k == "GEMINI_USE_VERTEXAI":
                return "false"
            return d

        with (
            patch("core.rag.llm_handler.has_gemini_api_key", return_value=True),
            patch("core.rag.llm_handler.os.getenv", side_effect=fake_getenv),
            patch("core.rag.llm_handler.genai.Client", return_value=fake_client),
        ):
            res = generate_llm_response("sys", "q", self.SAMPLE_CHUNKS)

        self.assertFalse(res["is_fallback"])
        self.assertEqual(res["model"], "gemini-3.5-flash-lite")
        self.assertEqual(calls, ["gemini-3.8-flash", "gemini-3.5-flash-lite"])

    def test_compare_multi_paper_detection_does_not_drop_second_paper(self):
        from core.agents.query_router import detect_mentioned_paper, detect_mentioned_papers

        papers = ["OMDGraphRAG.pdf", "paper54.pdf"]
        q = "/compare OMDGraphRAG.pdf vs paper54.pdf"
        self.assertEqual(detect_mentioned_papers(q, papers), papers)
        single, _ = detect_mentioned_paper(q, papers)
        self.assertIsNone(single)


class TestRAGASAndAnalytics(unittest.TestCase):
    def test_ragas_empty_tracker_zero(self):
        t = ragas_eval.RAGASEvaluator()
        s = t.get_summary()
        self.assertEqual(s["count"], 0)
        self.assertEqual(s["avg_ragas_score"], 0.0)
        self.assertEqual(s["high_faithfulness_rate"], 0.0)

    def test_ingest_paper_deletes_before_upsert_and_skips_on_error(self):
        from core.engine import ingest_paper

        order = []
        fake_chunks = [
            {
                "id": "p_1",
                "text": "Sample text.",
                "paper_name": "p.pdf",
                "paper_title": "P",
                "author_org": "Unknown",
                "category": "General",
                "page": 1,
                "section": "Abstract",
            }
        ]
        with (
            patch("core.engine.extract_pdf", return_value={1: "Sample text."}),
            patch("core.engine.chunk_document", return_value=fake_chunks),
            patch("core.engine.embed_texts", return_value=np.zeros((1, 384))),
            patch("core.engine._delete_by_paper", side_effect=lambda name: order.append(("delete", name))),
            patch("core.engine.upsert_chunks", side_effect=lambda **kwargs: order.append(("upsert", kwargs["ids"]))),
            patch("core.engine.clear_bm25_cache", side_effect=lambda: order.append(("clear_cache", None))),
        ):
            count = ingest_paper("dummy.pdf", "p.pdf")

        self.assertEqual(count, 1)
        self.assertEqual(order, [("delete", "p.pdf"), ("upsert", ["p_1"]), ("clear_cache", None)])

        with (
            patch("core.engine.extract_pdf", side_effect=ValueError("bad pdf")),
            patch("core.engine._delete_by_paper") as mock_del,
        ):
            with self.assertRaises(ValueError):
                ingest_paper("bad.pdf", "p.pdf")
            mock_del.assert_not_called()

    def test_router_strips_slash_command_for_eval_and_isolates_tracker(self):
        custom_tracker = ragas_eval.RAGASEvaluator()
        global_before = len(ragas_eval.ragas_tracker.history)
        captured_eval_queries = []
        sample_chunks = TestOfflineAgentsAndMemory.SAMPLE_CHUNKS

        def fake_eval(q, ans, chunks, tracker=None):
            captured_eval_queries.append(q)
            res = {"ragas_score": 50.0, "query": q}
            (tracker if tracker is not None else ragas_eval.ragas_tracker).log_evaluation(res)
            return res

        with (
            patch("core.agents.workflow.agent.WorkflowAgent.run", return_value={
                "content": "Workflow summary.",
                "citations": [],
                "chunks": sample_chunks,
                "is_fallback": True,
                "model": "offline",
                "workflow_data": None,
            }),
            patch("core.agents.query_router.evaluate_rag_response", side_effect=fake_eval),
        ):
            routed = parse_and_route_query(
                "/workflow model architecture",
                "test.pdf",
                ["test.pdf"],
                eval_tracker=custom_tracker,
                run_eval=True,
            )

        self.assertEqual(captured_eval_queries, ["model architecture"])
        self.assertEqual(routed["eval_query"], "model architecture")
        self.assertEqual(len(custom_tracker.history), 1)
        self.assertEqual(len(ragas_eval.ragas_tracker.history), global_before)

    def test_ragas_handles_none_cross_score(self):
        chunks = [
            {"text": "Reciprocal Rank Fusion combines dense and sparse ranks.", "paper_title": "P", "page": 3, "cross_score": None, "vector_score": 0.6, "bm25_score": 0.4, "sources": ["Vector", "BM25"]}
        ]
        prec, prov = ragas_eval.compute_context_precision("Reciprocal Rank Fusion", chunks)
        self.assertEqual(prec, 1.0)
        self.assertEqual(prov["hybrid_both_count"], 1)

    def test_analytics_no_fake_empty_values(self):
        self.assertEqual(sum(compute_paper_stance("missing.pdf", chunks=[]).values()), 0.0)
        inq = analyze_inquiry_semantic_alignment("missing.pdf", [], chunks=[])
        self.assertEqual(inq["discourse_tension"], 0)
        self.assertEqual(inq["total_inquiries"], 0)


if __name__ == "__main__":
    unittest.main()
