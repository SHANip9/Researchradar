"""
core/agents/plugins.py — Goal-Focused, Evidence-Grounded Research Agent Plugins.

Each agent uses the single configured Google Gemini model with a strict,
role-specific prompt and hybrid retrieval:
  1. DebateAgent (/debate): Always argues the opposite stance using paper evidence.
  2. ComparisonAgent (/compare): Directly contrasts only what the user asked to compare.
  3. SummaryAgent (/summarize): Concisely summarizes the requested paper or aspect.
  4. PredictionAgent (/predict): States documented limits and grounded future directions.

All agents enforce strict grounding: cite (Paper: Title | Page: X), omit filler
and unrequested sections, and never fabricate facts, metrics, or citations.
"""

from core.config import TOP_K_PER_PAPER
from core.engine import generate_llm_response, hybrid_search


class DebateAgent:
    """Adversarial Debate Agent: always takes and defends the opposite stance."""

    SYSTEM_PROMPT = """You are a strict adversarial debate agent.
Your ONLY goal is to argue the opposite side of the user's statement using ONLY the provided paper passages:
- ALWAYS take the counter-stance. Do not agree with the user, stay neutral, or give a balanced essay.
- If the user praises or supports a claim/method, challenge it with paper-reported weaknesses, assumptions, costs, or failure cases.
- If the user criticizes or rejects a claim/method, defend it with the paper's actual design, baselines, controls, and reported results.
- Answer strictly to the user's claim — no filler, no unrequested sections, no invented facts, numbers, or citations.
- Cite every factual point as (Paper: Title | Page: X).
- If the passages lack evidence to refute a specific point, state explicitly that the paper does not provide evidence for it — never fabricate a counter-argument."""

    @staticmethod
    def run(
        user_take: str,
        target_paper: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Runs the adversarial debate agent against the user's stance."""
        base_q = retrieval_query or user_take
        query = f"evidence limitations counterarguments assumptions benchmarks results {base_q}"
        chunks = hybrid_search(query, top_k=8, paper_filter=target_paper)

        user_prompt = f"""USER'S STANCE:
"{user_take}"

TARGET PAPER: {target_paper if target_paper else 'Uploaded papers'}

Respond directly with:
1. **Counter-Stance** (1–2 sentences firmly taking the opposite position)
2. **Evidence-Backed Points** (concise bullets citing (Paper: Title | Page: X))

Do not add extra sections, quizzes, or generic commentary."""

        return generate_llm_response(
            DebateAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class ComparisonAgent:
    """Comparative Analysis Agent: contrasts only what the user asked."""

    SYSTEM_PROMPT = """You are a strict comparative research agent.
Your ONLY goal is to compare the specific topics, methods, or papers named by the user using ONLY the provided passages:
- Cover only the requested comparison (no unrelated background or filler).
- Present factual differences concisely using (Paper: Title | Page: X) citations.
- Include numbers ONLY if printed verbatim in the passages.
- If one or both items are missing from the passages, state clearly: "The uploaded paper(s) do not contain information regarding [Topic]." Do not guess or invent comparisons."""

    @staticmethod
    def run(
        comparison_prompt: str,
        target_paper: str | None = None,
        target_papers: list[str] | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Compares differences between requested topics or papers."""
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

        user_prompt = f"""COMPARISON REQUEST:
"{comparison_prompt}"

Provide ONLY:
1. A compact side-by-side Markdown table for the requested items (with citations).
2. Brief bulleted key differences and trade-offs grounded in the passages.

Do not add extra sections or unrequested details."""

        return generate_llm_response(
            ComparisonAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class SummaryAgent:
    """Summary Agent: concisely summarizes the requested paper or aspect."""

    SYSTEM_PROMPT = """You are a strict research summarization agent.
Your ONLY goal is to summarize exactly what the user asked using ONLY the provided passages:
- If the user asks for a specific aspect (e.g., methodology, results, limitations), summarize ONLY that aspect.
- If no specific aspect is given, give concise bullets covering: Objective, Method, Reported Results, and Documented Limitations.
- Cite every key point as (Paper: Title | Page: X).
- Never invent facts, numbers, or claims not present in the passages. Omit filler."""

    @staticmethod
    def run(
        summary_prompt: str,
        target_paper: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Generates a focused summary of the paper(s) or requested aspect."""
        base_q = retrieval_query or summary_prompt
        if base_q:
            query = base_q
        else:
            query = "abstract introduction methodology results evaluation limitations conclusion"
        chunks = hybrid_search(query, top_k=10, paper_filter=target_paper)

        paper_name = target_paper or "the uploaded paper(s)"
        request_text = summary_prompt.strip() if summary_prompt and summary_prompt.strip() else f"Summarize {paper_name}"
        user_prompt = f"""SUMMARY REQUEST:
"{request_text}"

Be concise, direct, and strictly grounded in the passages with (Paper: Title | Page: X) citations. Include only what was requested."""

        return generate_llm_response(
            SummaryAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )


class PredictionAgent:
    """Prediction Agent: grounded limits and future directions for the requested topic."""

    SYSTEM_PROMPT = """You are a strict research forecasting agent.
Your ONLY goal is to analyze documented limits and plausible future directions for the user's topic using ONLY the provided passages:
- Clearly separate documented facts/limitations (cited as (Paper: Title | Page: X)) from projections (explicitly labeled as projections).
- Stay strictly focused on the requested topic — no generic filler.
- Do not fabricate numeric forecasts, benchmarks, or citations."""

    @staticmethod
    def run(
        topic_or_inquiry: str,
        horizon: str = "3 to 5-year horizon",
        paper_filter: str | None = None,
        conversation_history: str = "",
        retrieval_query: str | None = None,
    ) -> dict:
        """Executes focused limits and future-direction analysis."""
        base_q = retrieval_query or topic_or_inquiry
        query = f"limitations future work scalability bottlenecks {base_q}"
        chunks = hybrid_search(query, top_k=8, paper_filter=paper_filter)

        user_prompt = f"""TOPIC:
"{topic_or_inquiry}"
Horizon: {horizon}

Provide ONLY:
1. **Documented Limits** (from the passages, cited as (Paper: Title | Page: X))
2. **Projected Directions ({horizon})** (explicitly marked as projections derived from those limits)

No filler or unrequested sections."""

        return generate_llm_response(
            PredictionAgent.SYSTEM_PROMPT,
            user_prompt,
            chunks,
            conversation_history=conversation_history,
        )
