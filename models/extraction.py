"""
Pydantic models for LLM-extracted technical content from patent full texts.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MethylationSite(BaseModel):
    """A specific CpG site or genomic locus mentioned in the patent."""
    gene_name: Optional[str] = None         # e.g. "BRCA1", "MLH1"
    chromosome: Optional[str] = None        # e.g. "chr17"
    position: Optional[str] = None          # e.g. "41246481"
    cpg_island: Optional[str] = None        # CpG island name if mentioned
    context: Optional[str] = None           # brief surrounding text


class TechExtraction(BaseModel):
    """Structured technical content extracted by LLM from patent description."""
    patent_id: str

    # Detection platform / method
    detection_method: Optional[str] = None
    # e.g. "EPIC array", "WGBS", "RRBS", "ddPCR", "NGS", "pyrosequencing"

    platform_mentioned: List[str] = Field(default_factory=list)
    # e.g. ["Illumina EPIC", "Illumina 450K", "Ion Torrent"]

    # Sample information
    sample_type: Optional[str] = None
    # e.g. "blood", "cfDNA", "tissue", "urine", "FFPE"

    # Cancer information
    cancer_types: List[str] = Field(default_factory=list)
    # e.g. ["breast cancer", "lung cancer", "colorectal cancer"]

    # Methylation sites
    methylation_sites: List[MethylationSite] = Field(default_factory=list)

    # Performance metrics (if reported)
    sensitivity: Optional[str] = None       # e.g. "92%", ">90%"
    specificity: Optional[str] = None       # e.g. "95%"
    auc: Optional[str] = None              # e.g. "0.97"

    # Key claims summary (≤3 items)
    key_claims: List[str] = Field(default_factory=list)

    # EPIC-specific flag
    epic_platform: bool = False

    # Extraction metadata
    extraction_model: Optional[str] = None
    extraction_timestamp: datetime = Field(default_factory=datetime.utcnow)
    extraction_confidence: Optional[float] = None  # 0–1

    # Raw LLM response (for debugging)
    raw_llm_response: Optional[str] = None


class RelevanceScore(BaseModel):
    """LLM relevance scoring result for a patent."""
    patent_id: str
    score: float                            # 0.0–1.0
    is_relevant: bool
    epic_platform: bool = False
    reasoning: Optional[str] = None
    model_used: str = "gpt-4o"
    scored_at: datetime = Field(default_factory=datetime.utcnow)
