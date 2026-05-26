"""
LangGraph graph definition for the methylation patent intelligence agent.

Graph topology:
  START
    → keyword_expander
    → [espacenet_searcher, google_patent_searcher, zhhuanli_searcher]  (parallel fan-out)
    → family_deduplicator
    → relevance_filter
    → full_text_fetcher
    → [metadata_extractor, tech_content_extractor]  (parallel fan-out)
    → sequence_downloader
    → storage_writer
    → END
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import List, Optional

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    espacenet_searcher,
    family_deduplicator,
    full_text_fetcher,
    google_patent_searcher,
    keyword_expander,
    metadata_extractor,
    relevance_filter,
    sequence_downloader,
    storage_writer,
    tech_content_extractor,
    zhhuanli_searcher,
)
from agent.state import AgentState, QueryConfig
from models.patent import RunMetadata

logger = logging.getLogger(__name__)


def _merge_searcher_results(states: list[AgentState]) -> AgentState:
    """Fan-in reducer: merge raw_results from parallel searchers."""
    merged_raw = []
    merged_errors = []
    base = states[0]
    for s in states:
        merged_raw.extend(s.get("raw_results", []))
        merged_errors.extend(s.get("errors", []))
    return {**base, "raw_results": merged_raw, "errors": merged_errors}


def _merge_extractor_results(states: list[AgentState]) -> AgentState:
    """Fan-in reducer: merge extracted + filtered from parallel extractors."""
    base = states[0]
    # metadata_extractor updates 'filtered' in-place
    # tech_content_extractor writes to 'extracted'
    merged_filtered = base.get("filtered", [])
    merged_extracted = []
    merged_errors = list(base.get("errors", []))
    for s in states:
        if s.get("extracted"):
            merged_extracted.extend(s["extracted"])
        if s.get("filtered") and len(s["filtered"]) > len(merged_filtered):
            merged_filtered = s["filtered"]
        merged_errors.extend(s.get("errors", []))
    return {
        **base,
        "filtered": merged_filtered,
        "extracted": merged_extracted,
        "errors": merged_errors,
    }


def build_graph(sources: Optional[List[str]] = None) -> StateGraph:
    """
    Build and compile the LangGraph StateGraph.

    Args:
        sources: list of sources to use. Defaults to all three.
                 Options: ["espacenet", "google_patents", "zhhuanli"]
    """
    if sources is None:
        sources = ["espacenet", "google_patents", "zhhuanli"]

    graph = StateGraph(AgentState)

    # ── Node registration ────────────────────────────────────────────────────
    graph.add_node("keyword_expander", keyword_expander)

    if "espacenet" in sources:
        graph.add_node("espacenet_searcher", espacenet_searcher)
    if "google_patents" in sources:
        graph.add_node("google_patent_searcher", google_patent_searcher)
    if "zhhuanli" in sources:
        graph.add_node("zhhuanli_searcher", zhhuanli_searcher)

    graph.add_node("family_deduplicator", family_deduplicator)
    graph.add_node("relevance_filter", relevance_filter)
    graph.add_node("full_text_fetcher", full_text_fetcher)
    graph.add_node("metadata_extractor", metadata_extractor)
    graph.add_node("tech_content_extractor", tech_content_extractor)
    graph.add_node("sequence_downloader", sequence_downloader)
    graph.add_node("storage_writer", storage_writer)

    # ── Edges ────────────────────────────────────────────────────────────────
    # START → keyword_expander
    graph.add_edge(START, "keyword_expander")

    # keyword_expander → parallel searchers
    for source in sources:
        node_name = f"{source}_searcher" if source != "google_patents" else "google_patent_searcher"
        graph.add_edge("keyword_expander", node_name)

    # All searchers → family_deduplicator
    searcher_nodes = []
    if "espacenet" in sources:
        searcher_nodes.append("espacenet_searcher")
    if "google_patents" in sources:
        searcher_nodes.append("google_patent_searcher")
    if "zhhuanli" in sources:
        searcher_nodes.append("zhhuanli_searcher")

    for node in searcher_nodes:
        graph.add_edge(node, "family_deduplicator")

    # Sequential pipeline
    graph.add_edge("family_deduplicator", "relevance_filter")
    graph.add_edge("relevance_filter", "full_text_fetcher")

    # full_text_fetcher → parallel extractors
    graph.add_edge("full_text_fetcher", "metadata_extractor")
    graph.add_edge("full_text_fetcher", "tech_content_extractor")

    # Both extractors → sequence_downloader
    graph.add_edge("metadata_extractor", "sequence_downloader")
    graph.add_edge("tech_content_extractor", "sequence_downloader")

    # sequence_downloader → storage_writer → END
    graph.add_edge("sequence_downloader", "storage_writer")
    graph.add_edge("storage_writer", END)

    return graph.compile()


def run_agent(
    core_keywords: Optional[List[str]] = None,
    batch_size_per_source: int = 50,
    time_range: Optional[str] = None,
    jurisdictions: Optional[List[str]] = None,
    relevance_threshold: float = 0.6,
    sources: Optional[List[str]] = None,
    skip_sequences: bool = False,
) -> AgentState:
    """
    Run the full methylation patent agent pipeline.

    Args:
        core_keywords: list of core search keywords
        batch_size_per_source: max patents per source (default 50)
        time_range: date range string e.g. "2020,2025" or None
        jurisdictions: list of patent office codes or [] for all
        relevance_threshold: LLM relevance score cutoff (0–1)
        sources: which sources to search
        skip_sequences: skip sequence listing download

    Returns:
        Final AgentState with all results
    """
    if core_keywords is None:
        core_keywords = [
            "DNA methylation", "EPIC array", "methylation cancer detection",
            "bisulfite sequencing", "cfDNA methylation",
        ]

    run_id = str(uuid.uuid4())[:8]
    logger.info("Starting methylation patent agent run [%s]", run_id)

    initial_state: AgentState = {
        "query_config": QueryConfig(
            core_keywords=core_keywords,
            batch_size_per_source=batch_size_per_source,
            time_range=time_range,
            jurisdictions=jurisdictions or [],
            relevance_threshold=relevance_threshold,
            skip_sequences=skip_sequences,
            sources=sources or ["espacenet", "google_patents", "zhhuanli"],
        ),
        "raw_results": [],
        "deduplicated": [],
        "filtered": [],
        "relevance_scores": [],
        "full_texts": [],
        "extracted": [],
        "sequences": [],
        "errors": [],
        "run_metadata": RunMetadata(
            run_id=run_id,
            sources_used=sources or ["espacenet", "google_patents", "zhhuanli"],
        ),
    }

    graph = build_graph(sources=sources)
    final_state = graph.invoke(initial_state)

    # Log summary
    meta = final_state.get("run_metadata")
    logger.info("=" * 60)
    logger.info("Run [%s] complete", run_id)
    logger.info("  Raw results:      %d", len(final_state.get("raw_results", [])))
    logger.info("  After dedup:      %d", len(final_state.get("deduplicated", [])))
    logger.info("  After filter:     %d", len(final_state.get("filtered", [])))
    logger.info("  Extractions:      %d", len(final_state.get("extracted", [])))
    logger.info("  Sequence files:   %d", len(final_state.get("sequences", [])))
    logger.info("  Errors:           %d", len(final_state.get("errors", [])))
    logger.info("=" * 60)

    return final_state
