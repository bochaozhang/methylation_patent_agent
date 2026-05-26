"""
Node 4: relevance_filter
LLM-based relevance scoring. Filters patents below threshold.
Also flags EPIC platform mentions.
"""
from __future__ import annotations

import logging
import os
from typing import List

from agent.state import AgentState
from models.extraction import RelevanceScore
from models.patent import ErrorRecord, Patent
from tools.llm_client import (
    LLMClient,
    RELEVANCE_SYSTEM,
    RELEVANCE_USER_TEMPLATE,
)

logger = logging.getLogger(__name__)


def relevance_filter(state: AgentState) -> AgentState:
    """Score and filter patents by methylation relevance."""
    config = state.get("query_config", {})
    patents: List[Patent] = state.get("deduplicated", [])
    errors = list(state.get("errors", []))
    threshold = config.get("relevance_threshold", 0.6)

    if not patents:
        return {**state, "filtered": [], "relevance_scores": []}

    logger.info("Scoring relevance for %d patents (threshold=%.1f)", len(patents), threshold)

    # Check if LLM is available
    has_llm = bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("OLLAMA_BASE_URL")
    )

    scores: List[RelevanceScore] = []
    filtered: List[Patent] = []

    if has_llm:
        try:
            llm = LLMClient()
            batch_size = 10
            for i in range(0, len(patents), batch_size):
                batch = patents[i : i + batch_size]
                for patent in batch:
                    try:
                        result = llm.complete_json(
                            RELEVANCE_SYSTEM,
                            RELEVANCE_USER_TEMPLATE.format(
                                patent_id=patent.patent_id,
                                title=patent.title_en or patent.title_zh or "",
                                abstract=(patent.abstract_en or patent.abstract_zh or "")[:500],
                            ),
                        )
                        score_val = float(result.get("score", 0.0))
                        is_relevant = result.get("is_relevant", score_val >= threshold)
                        epic = result.get("epic_platform", False)

                        score = RelevanceScore(
                            patent_id=patent.patent_id,
                            score=score_val,
                            is_relevant=is_relevant,
                            epic_platform=epic,
                            reasoning=result.get("reasoning"),
                            model_used=llm.model,
                        )
                        scores.append(score)

                        if score_val >= threshold:
                            patent.relevance_score = score_val
                            patent.epic_platform_flag = epic
                            filtered.append(patent)

                    except Exception as e:
                        logger.warning("Scoring failed for %s: %s", patent.patent_id, e)
                        # On failure, include patent with default score
                        patent.relevance_score = 0.5
                        filtered.append(patent)
                        errors.append(ErrorRecord(
                            node="relevance_filter",
                            patent_id=patent.patent_id,
                            error_type="llm_error",
                            message=str(e),
                        ))
        except Exception as e:
            logger.error("LLM client init failed: %s — passing all patents", e)
            filtered = patents
    else:
        # No LLM: use keyword-based heuristic scoring
        logger.info("No LLM available, using keyword heuristic scoring")
        methylation_keywords = {
            "methylation", "methylated", "bisulfite", "cpg", "epic", "850k",
            "450k", "wgbs", "rrbs", "cfDNA", "epigenetic", "甲基化",
        }
        for patent in patents:
            text = " ".join(filter(None, [
                patent.title_en, patent.title_zh,
                patent.abstract_en, patent.abstract_zh,
            ])).lower()
            hits = sum(1 for kw in methylation_keywords if kw.lower() in text)
            score_val = min(1.0, hits / 3.0)
            epic = any(k in text for k in ["epic", "850k", "methylationepic"])

            score = RelevanceScore(
                patent_id=patent.patent_id,
                score=score_val,
                is_relevant=score_val >= threshold,
                epic_platform=epic,
                reasoning="keyword heuristic",
                model_used="heuristic",
            )
            scores.append(score)

            if score_val >= threshold:
                patent.relevance_score = score_val
                patent.epic_platform_flag = epic
                filtered.append(patent)

    logger.info(
        "Relevance filter: %d/%d patents passed (threshold=%.1f)",
        len(filtered), len(patents), threshold,
    )
    epic_count = sum(1 for p in filtered if p.epic_platform_flag)
    logger.info("EPIC platform flag: %d patents", epic_count)

    return {
        **state,
        "filtered": filtered,
        "relevance_scores": scores,
        "errors": errors,
    }
