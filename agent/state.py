"""
LangGraph AgentState — shared state passed between all nodes.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

from models.patent import (
    RawPatent, Patent, PatentFullText,
    SequenceFile, ErrorRecord, RunMetadata,
)
from models.extraction import TechExtraction, RelevanceScore


class QueryConfig(TypedDict, total=False):
    """User-supplied search configuration."""
    core_keywords: List[str]            # e.g. ["DNA methylation", "EPIC array"]
    batch_size_per_source: int          # default 50
    time_range: Optional[str]           # e.g. "2020,2025" or None
    jurisdictions: List[str]            # e.g. ["US","EP"] or []
    relevance_threshold: float          # default 0.6
    skip_sequences: bool                # skip sequence download step
    sources: List[str]                  # ["espacenet","google_patents","zhhuanli"]


class ExpandedKeywords(TypedDict, total=False):
    """Keyword expansion output from keyword_expander node."""
    synonyms_en: List[str]
    synonyms_zh: List[str]
    ipc_codes: List[str]
    cpc_codes: List[str]
    ops_query: str                      # CQL query string for OPS
    google_query: str                   # query string for Google Patents
    zhhuanli_query: str                 # query string for 专利汇


class AgentState(TypedDict, total=False):
    """Full shared state for the methylation patent agent graph."""
    # ── Input ──────────────────────────────────────────────
    query_config: QueryConfig

    # ── Node 1: keyword expansion ──────────────────────────
    expanded_keywords: ExpandedKeywords

    # ── Node 2: parallel search results ────────────────────
    raw_results: List[RawPatent]

    # ── Node 3: family deduplication ───────────────────────
    deduplicated: List[Patent]

    # ── Node 4: relevance filter ────────────────────────────
    filtered: List[Patent]
    relevance_scores: List[RelevanceScore]

    # ── Node 5: full-text fetch ─────────────────────────────
    full_texts: List[PatentFullText]

    # ── Node 6: extraction ──────────────────────────────────
    extracted: List[TechExtraction]

    # ── Node 7: sequence download ───────────────────────────
    sequences: List[SequenceFile]

    # ── Cross-cutting ───────────────────────────────────────
    errors: List[ErrorRecord]
    run_metadata: RunMetadata
