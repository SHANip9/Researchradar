"""
tests/test_workflow_agent.py — Unit & Pipeline Tests for the 7-Stage /workflow Agent.
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.agents.workflow.agent import WorkflowAgent
from core.agents.workflow.graph_builder import analyze_topology, normalize_graph
from core.agents.workflow.graph_validator import prune_unsupported, validate_graph
from core.agents.workflow.intent_classifier import classify_intent
from core.agents.workflow.mermaid_generator import build_overview_graph, clean_label, generate_mermaid
from core.agents.workflow.query_planner import generate_subqueries
from core.agents.workflow.section_ranker import rank_chunks_section_aware
from memory.workflow_cache import WorkflowCache


SAMPLE_CHUNKS = [
    {
        "id": "ch1",
        "evidence_id": "C1",
        "paper_name": "p1.pdf",
        "paper_title": "Paper One",
        "page": 2,
        "section": "Methodology",
        "text": "Raw sequence input is normalized and passed into a CNN branch and a Transformer branch in parallel.",
        "confidence": 0.9,
        "subquery_hits": 4,
    },
    {
        "id": "ch2",
        "evidence_id": "C2",
        "paper_name": "p1.pdf",
        "paper_title": "Paper One",
        "page": 3,
        "section": "System Architecture",
        "text": "Features from both branches are fused and sent to a linear classifier to output the predicted class.",
        "confidence": 0.85,
        "subquery_hits": 3,
    },
]


class TestWorkflowIntentAndPlanner(unittest.TestCase):
    def test_heuristic_intents_when_llm_offline(self):
        with patch("core.agents.workflow.intent_classifier.call_gemini_text", return_value=(None, "", "offline")):
            i_arch = classify_intent("generate the model architecture")
            self.assertEqual(i_arch["intent"], "MODEL_ARCHITECTURE")
            i_motive = classify_intent("what is the main moto of this research paper")
            self.assertEqual(i_motive["intent"], "RESEARCH_MOTIVATION")
            i_train = classify_intent("explain the training process")
            self.assertEqual(i_train["intent"], "TRAINING_PIPELINE")
            i_inf = classify_intent("explain the inference process")
            self.assertEqual(i_inf["intent"], "INFERENCE_PIPELINE")
            i_data = classify_intent("explain data preprocessing")
            self.assertEqual(i_data["intent"], "DATA_PIPELINE")
            i_alg = classify_intent("explain the proposed algorithm")
            self.assertEqual(i_alg["intent"], "ALGORITHM")
            i_simp = classify_intent("simplify the previous diagram", has_cached_workflow=True)
            self.assertEqual(i_simp["followup_action"], "simplify")
            i_node = classify_intent("explain node N4", has_cached_workflow=True)
            self.assertEqual(i_node["followup_action"], "explain_node")
            self.assertEqual(i_node["target_node_id"], "N4")

    def test_query_planner_generates_diverse_subqueries(self):
        arch_q = generate_subqueries("model architecture", {"intent": "MODEL_ARCHITECTURE", "target": "proposed model"})
        self.assertGreaterEqual(len(arch_q), 8)
        motive_q = generate_subqueries("main motive", {"intent": "RESEARCH_MOTIVATION", "target": "research objective"})
        self.assertGreaterEqual(len(motive_q), 8)


class TestSectionRankerAndGraph(unittest.TestCase):
    def test_section_ranker_excludes_references_and_scores_formula(self):
        chunks = [
            {"id": "ref", "section": "References", "text": "architecture references", "confidence": 1.0, "subquery_hits": 5},
            {"id": "meth", "section": "Methodology", "text": "proposed architecture layers Figure 2", "confidence": 0.9, "subquery_hits": 4},
            {"id": "intro", "section": "Introduction", "text": "general intro text", "confidence": 0.5, "subquery_hits": 1},
        ]
        ranked = rank_chunks_section_aware(
            chunks,
            {"intent": "MODEL_ARCHITECTURE", "target": "architecture"},
            "model architecture",
            total_subqueries=5,
        )
        self.assertTrue(all(c["id"] != "ref" for c in ranked))
        self.assertEqual(ranked[0]["id"], "meth")
        self.assertGreater(ranked[0]["score_final"], ranked[1]["score_final"])

    def test_graph_builder_merges_duplicates_and_detects_parallel_and_cycle(self):
        raw = {
            "model_name": "DualNet",
            "workflow_type": "MODEL_ARCHITECTURE",
            "nodes": [
                {"id": "N1", "name": "Input", "type": "input", "evidence": ["C1"]},
                {"id": "N2", "name": "CNN Branch", "type": "model", "evidence": ["C1"]},
                {"id": "N2b", "name": "cnn branch", "type": "model", "evidence": ["C2"]},
                {"id": "N3", "name": "Transformer Branch", "type": "model", "evidence": ["C1"]},
                {"id": "N4", "name": "Fusion", "type": "fusion", "evidence": ["C2"]},
            ],
            "edges": [
                {"source": "N1", "target": "N2", "relation": "raw", "evidence": ["C1"]},
                {"source": "N1", "target": "N3", "relation": "raw", "evidence": ["C1"]},
                {"source": "N2b", "target": "N4", "relation": "feat", "evidence": ["C2"]},
                {"source": "N3", "target": "N4", "relation": "feat", "evidence": ["C2"]},
            ],
        }
        g = normalize_graph(raw)
        self.assertEqual(len(g["nodes"]), 4)
        topo = analyze_topology(g)
        self.assertTrue(topo["has_parallel_branches"])
        self.assertFalse(topo["has_cycle"])
        self.assertEqual(topo["component_count"], 1)

    def test_validator_catches_invalid_citations_and_prunes(self):
        graph = normalize_graph({
            "nodes": [
                {"id": "N1", "name": "Input", "type": "input", "evidence": ["C1"]},
                {"id": "N2", "name": "Hallucinated BatchNorm", "type": "model", "evidence": ["C99"]},
                {"id": "N3", "name": "Output", "type": "output", "evidence": ["C2"]},
            ],
            "edges": [
                {"source": "N1", "target": "N2", "relation": "x", "evidence": ["C1"]},
                {"source": "N2", "target": "N3", "relation": "y", "evidence": ["C99"]},
            ],
        })
        report = validate_graph(graph, SAMPLE_CHUNKS, "p1.pdf", {"intent": "MODEL_ARCHITECTURE"})
        self.assertFalse(report["valid"])
        pruned = prune_unsupported(graph, SAMPLE_CHUNKS, "p1.pdf")
        self.assertEqual([n["id"] for n in pruned["nodes"]], ["N1", "N3"])
        self.assertEqual(pruned["edges"], [])
        self.assertTrue(any("Hallucinated BatchNorm" in m for m in pruned["missing_information"]))


class TestMermaidAndAgent(unittest.TestCase):
    def test_clean_label_and_generate_mermaid(self):
        self.assertNotIn("<script>", clean_label('Model <script>"x"</script>'))
        graph = {
            "nodes": [
                {"id": "N1", "name": "Input Seq", "type": "input"},
                {"id": "N2", "name": "Converged?", "type": "decision"},
                {"id": "N3", "name": "Output Class", "type": "output"},
            ],
            "edges": [
                {"source": "N1", "target": "N2", "relation": "logits"},
                {"source": "N2", "target": "N3", "relation": "yes"},
            ],
        }
        mmd = generate_mermaid(graph, direction="TD")
        self.assertIn("flowchart TD", mmd)
        self.assertIn('N0(["Input Seq"])', mmd)
        self.assertIn('N1{"Converged"}', mmd)
        self.assertIn('N2(["Output Class"])', mmd)
        from core.theme import PALETTE

        self.assertIn(f"classDef input fill:{PALETTE['node_input_bg']}", mmd)
        self.assertIn('-->|"logits"|', mmd)

        many = {
            "nodes": [{"id": f"N{i}", "name": f"Stage {i}", "type": "processing"} for i in range(12)],
            "edges": [],
        }
        ov = build_overview_graph(many, max_nodes=6)
        self.assertLessEqual(len(ov["nodes"]), 6)

    def test_multi_paper_ambiguity_asks_user_to_select(self):
        res = WorkflowAgent.run("model architecture", paper_id=None, papers_in_db=["a.pdf", "b.pdf"])
        self.assertIn("select a single research paper", res["content"].lower())

    def test_agent_repair_loop_and_explain_node_cache(self):
        bad_json = json.dumps({
            "model_name": "TestNet",
            "workflow_type": "MODEL_ARCHITECTURE",
            "objective": "Classify text",
            "nodes": [
                {"id": "N1", "name": "Input", "type": "input", "description": "raw", "evidence": ["C1"]},
                {"id": "N2", "name": "Ghost", "type": "model", "description": "bad", "evidence": ["C99"]},
            ],
            "edges": [{"source": "N1", "target": "N2", "relation": "to", "evidence": ["C1"]}],
            "missing_information": [],
        })
        repaired_json = json.dumps({
            "model_name": "TestNet",
            "workflow_type": "MODEL_ARCHITECTURE",
            "objective": "Classify text",
            "nodes": [
                {"id": "N1", "name": "Input", "type": "input", "description": "raw sequence", "evidence": ["C1"]},
                {"id": "N2", "name": "Classifier", "type": "output", "description": "predicts class", "evidence": ["C2"]},
            ],
            "edges": [{"source": "N1", "target": "N2", "relation": "fused features", "evidence": ["C2"]}],
            "missing_information": [],
        })
        intent_json = json.dumps({"intent": "MODEL_ARCHITECTURE", "target": "TestNet", "detail_level": "standard"})

        with (
            patch("core.agents.workflow.agent.build_workflow_context", return_value=SAMPLE_CHUNKS),
            patch("core.agents.workflow.agent.merge_additional_evidence", return_value=SAMPLE_CHUNKS),
            patch("core.agents.workflow.intent_classifier.call_gemini_text", return_value=(intent_json, "gemini-3.5-flash-lite", None)),
            patch("core.agents.workflow.information_extractor.call_gemini_text", side_effect=[
                (bad_json, "gemini-3.5-flash-lite", None),
                (repaired_json, "gemini-3.5-flash-lite", None),
            ]),
        ):
            res = WorkflowAgent.run("generate model architecture", paper_id="p1.pdf", papers_in_db=["p1.pdf"])

        wf = res["workflow_data"]
        self.assertEqual(wf["status"], "success")
        self.assertTrue(wf["validation"]["valid"])
        self.assertEqual(wf["validation"]["repair_attempts"], 1)
        self.assertIn("flowchart TD", wf["mermaid_detailed"])

        cache = WorkflowCache()
        cache.store("p1.pdf", wf)
        node_res = WorkflowAgent.run("explain node N2", paper_id="p1.pdf", papers_in_db=["p1.pdf"], cached_workflow=cache.get("p1.pdf"))
        self.assertIn("Classifier", node_res["content"])
        self.assertIn("C2", node_res["content"])


if __name__ == "__main__":
    unittest.main()
