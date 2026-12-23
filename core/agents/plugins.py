"""
core/plugins.py — Role-Prompted Research Agent Plugins for ResearchRadar.

Each agent uses the same single Google Gemini model with a role-specific
system prompt and hybrid retrieval (not separate models debating each other):
  1. DebateAgent (/debate): Argues the opposite stance to the user's statement.
  2. ComparisonAgent (/compare): Contrasts two topics or papers.
  3. WorkflowTableAgent (/workflow): Reconstructs pipeline as Mermaid flowchart + tables.
  4. SummaryAgent (/summarize): Produces a structured executive summary.
  5. PredictionAgent (/predict): Discusses limits and 3-5 year research directions.
"""

from core.config import TOP_K_PER_PAPER
from core.engine import generate_llm_response, hybrid_search


class DebateAgent:
    """Adversarial Debate Agent: argues the opposite side of the user's stance."""

    SYSTEM_PROMPT = """You are an adversarial academic peer reviewer.
Adopt the opposite stance to the user's argument using evidence from the provided paper passages:
- If the user praises a method or claim, challenge it by highlighting assumptions, failure cases, costs, and limitations reported in the paper.
- If the user criticizes or doubts the paper, defend it using the paper's empirical baselines, controls, and results.
- Cite every claim strictly as (Paper: Title | Page: X).
- Never invent facts or numbers. If the paper lacks evidence to challenge a point, state that clearly."""

    @staticmethod
    def run(
        user_take: str,
        target_paper: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Runs the adversarial debate agent against the user's stance."""
        base_q = retrieval_query or user_take
        query = f"evidence limitations counterarguments assumptions benchmarks {base_q}"
        chunks = hybrid_search(query, top_k=8, paper_filter=target_paper)

        user_prompt = f"""USER'S STANCE / ARGUMENT:
"{user_take}"

TARGET PAPER:
{target_paper if target_paper else 'Uploaded papers'}

INSTRUCTIONS:
Take the opposite side of the argument above and structure your response into:
1. **Counter-Thesis**
2. **Evidence-Based Rebuttals** (with paper and page citations)
3. **Assumptions and Vulnerabilities**
4. **Cross-Examination Questions** (3 probing questions)
5. **Summary Assessment** (qualitative; do not invent arbitrary numeric scores unless defined by the paper)"""

        return generate_llm_response(
            DebateAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class ComparisonAgent:
    """Comparative Analysis Agent: contrasts topics, methods, or papers."""

    SYSTEM_PROMPT = """You are a comparative research analyst.
Contrast the topics, methods, or papers requested by the user using only the provided passages:
- Compare methodology, assumptions, datasets, metrics, and reported trade-offs.
- Cite every claim strictly as (Paper: Title | Page: X).
- If one or both topics are absent from the retrieved passages, state clearly: "The uploaded paper(s) do not contain information regarding [Topic]." Do not invent details."""

    @staticmethod
    def run(
        comparison_prompt: str,
        target_paper: str | None = None,
        target_papers: list[str] | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Compares differences between topics or papers."""
        base_q = retrieval_query or comparison_prompt
        query = f"compare contrast difference trade-offs evaluation baseline {base_q}"
        if target_papers and len(target_papers) >= 2:
            per_paper_k = max(TOP_K_PER_PAPER, 4)
            chunks: list[dict] = []
            seen_ids: set[str] = set()
            for pname in target_papers:
                for c in hybrid_search(query, top_k=per_paper_k, paper_filter=pname):
                    if c.get("id") not in seen_ids:
                        seen_ids.add(c.get("id"))
                        chunks.append(c)
        else:
            chunks = hybrid_search(query, top_k=8, paper_filter=target_paper)

        user_prompt = f"""USER COMPARISON REQUEST:
"{comparison_prompt}"

INSTRUCTIONS:
Structure your response into:
1. **Side-by-Side Comparison Table**
2. **Methodological and Architectural Differences**
3. **Reported Empirical Results** (only numbers present in the retrieved text)
4. **Trade-offs and Constraints**
5. **Conclusion**"""

        return generate_llm_response(
            ComparisonAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class WorkflowTableAgent:
    """Workflow Agent: extracts architecture as Mermaid flowchart and result tables."""

    SYSTEM_PROMPT = """You are a research systems analyst.
Reconstruct the pipeline or architecture and experimental tables strictly from the provided passages:
1. Produce one valid Mermaid flowchart enclosed in ```mermaid ... ``` with `graph TD`.
2. Avoid raw HTML tags, parentheses inside unquoted node labels, or backticks inside labels.
3. Extract reported experimental, benchmark, or ablation results into clean Markdown tables with columns: [Method/Variant | Benchmark/Metric | Reported Value | Notes / Citation].
4. Every node, metric, and claim must come directly from the passages with (Paper: Title | Page: X). If the passages do not describe a workflow or table, state that explicitly."""

    @staticmethod
    def run(
        focus_aspect: str,
        target_paper: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Extracts architecture workflow and experimental result tables."""
        base_q = retrieval_query or focus_aspect
        query = f"architecture workflow pipeline framework steps methodology algorithm ablation table {base_q}"
        chunks = hybrid_search(query, top_k=8, paper_filter=target_paper)

        user_prompt = f"""USER WORKFLOW REQUEST:
"{focus_aspect}"

INSTRUCTIONS:
Reconstruct the workflow and tables strictly from the uploaded paper(s):
1. **Workflow Flowchart** (valid ```mermaid graph TD ... ``` block)
2. **Experimental and Ablation Table** (only values reported in the text)
3. **Key Findings and Limitations**"""

        return generate_llm_response(
            WorkflowTableAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class SummaryAgent:
    """Summary Agent: produces a structured executive summary of the paper."""

    SYSTEM_PROMPT = """You are a scientific research reviewer.
Produce a clear, structured executive summary strictly grounded in the provided passages:
- Cite page numbers as (Paper: Title | Page: X) for every major finding.
- Cover problem statement, contributions, methodology, reported results, limitations, and future directions.
- Never invent results or claim details not present in the retrieved text."""

    @staticmethod
    def run(
        summary_prompt: str,
        target_paper: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Generates a structured summary of the paper(s)."""
        base_q = retrieval_query or summary_prompt
        query = "abstract introduction contribution methodology results evaluation limitations conclusion"
        if base_q:
            query = f"{base_q} {query}"
        chunks = hybrid_search(query, top_k=10, paper_filter=target_paper)

        paper_name = target_paper or "the uploaded research paper(s)"
        user_prompt = f"""USER SUMMARY REQUEST:
"{summary_prompt if summary_prompt else f'Provide a structured summary of {paper_name}'}"

INSTRUCTIONS:
Summarize {paper_name} strictly from the retrieved text using:
1. **Problem Statement and Objective**
2. **Main Contributions**
3. **Methodology and Architecture**
4. **Reported Results and Metrics**
5. **Documented Limitations**
6. **Takeaways**"""

        return generate_llm_response(
            SummaryAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class PredictionAgent:
    """Prediction Agent: discusses limits and 3-5 year research directions."""

    SYSTEM_PROMPT = """You are a scientific researcher analyzing theoretical limits and future research directions.
- Ground every limitation and current capability strictly in the provided passages using (Paper: Title | Page: X).
- Clearly distinguish documented facts from plausible 3-5 year projections.
- Do not fabricate quantitative forecasts."""

    @staticmethod
    def run(
        topic_or_inquiry: str,
        horizon: str = "3 to 5-year horizon",
        paper_filter: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Executes limits and future-direction analysis."""
        base_q = retrieval_query or topic_or_inquiry
        query = f"limitations future work theoretical mechanism scalability future scope {base_q}"
        chunks = hybrid_search(query, top_k=8, paper_filter=paper_filter)

        user_prompt = f"""Analyze theoretical limits and future directions for:
"{topic_or_inquiry}"
Forecasting horizon: {horizon}

Structure your response into:
1. **Current Mechanisms and Evidence** (from the paper)
2. **Documented Limitations and Bottlenecks**
3. **Plausible {horizon} Directions** (clearly marked as projections)
4. **Open Research Questions** (3 concrete questions)"""

        return generate_llm_response(
            PredictionAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )
