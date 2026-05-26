"""
Pydantic data models for patent records at each pipeline stage.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Raw result from a single data source
# ─────────────────────────────────────────────
class RawPatent(BaseModel):
    """Minimally-processed record straight from a search source."""
    source_db: str                          # "espacenet" | "google_patents" | "zhhuanli"
    patent_id: str                          # e.g. "US20240123456A1"
    doc_number: Optional[str] = None        # OPS docdb number
    title_en: Optional[str] = None
    title_zh: Optional[str] = None
    abstract_en: Optional[str] = None
    abstract_zh: Optional[str] = None
    applicant: Optional[List[str]] = None
    inventor: Optional[List[str]] = None
    filing_date: Optional[str] = None       # ISO date string
    publication_date: Optional[str] = None
    ipc_codes: Optional[List[str]] = None
    cpc_codes: Optional[List[str]] = None
    priority_country: Optional[str] = None
    legal_status: Optional[str] = None
    source_url: Optional[str] = None
    raw_family_ids: Optional[List[str]] = None  # family IDs from source
    fetch_timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Deduplicated / family-annotated patent
# ─────────────────────────────────────────────
class Patent(RawPatent):
    """Patent record after family deduplication and annotation."""
    family_id: Optional[str] = None         # INPADOC family ID
    family_size: Optional[int] = None       # number of members in family
    is_earliest_priority: bool = False      # earliest priority in family?
    family_members: Optional[List[str]] = None  # other patent IDs in family
    dedup_method: Optional[str] = None      # "inpadoc" | "google_family" | "tfidf"
    relevance_score: Optional[float] = None
    epic_platform_flag: bool = False        # mentions EPIC/850K platform


# ─────────────────────────────────────────────
# Full-text content
# ─────────────────────────────────────────────
class PatentFullText(BaseModel):
    patent_id: str
    full_text_html: Optional[str] = None
    full_text_plain: Optional[str] = None
    claims_text: Optional[str] = None
    description_text: Optional[str] = None
    pdf_path: Optional[str] = None
    has_sequence_listing: bool = False
    fetch_timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Sequence listing entry
# ─────────────────────────────────────────────
class SequenceEntry(BaseModel):
    seq_id: str
    seq_type: str                           # "DNA" | "RNA" | "PRT"
    length: int
    organism: Optional[str] = None
    description: Optional[str] = None
    sequence: Optional[str] = None         # actual sequence string


class SequenceFile(BaseModel):
    patent_id: str
    format: str                             # "ST.25" | "ST.26"
    file_path: str
    entries: List[SequenceEntry] = Field(default_factory=list)
    entry_count: int = 0
    download_timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Error record
# ─────────────────────────────────────────────
class ErrorRecord(BaseModel):
    node: str
    patent_id: Optional[str] = None
    error_type: str
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Run metadata
# ─────────────────────────────────────────────
class RunMetadata(BaseModel):
    run_id: str
    start_time: datetime = Field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None
    total_raw: int = 0
    total_after_dedup: int = 0
    total_after_filter: int = 0
    total_extracted: int = 0
    total_sequences: int = 0
    sources_used: List[str] = Field(default_factory=list)
    errors_count: int = 0
