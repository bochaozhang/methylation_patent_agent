"""
Node 6a: metadata_extractor
Extracts and normalizes structured metadata fields from Patent objects.
Runs in parallel with tech_content_extractor.
"""
from __future__ import annotations

import logging
import re
from typing import List

from agent.state import AgentState
from models.patent import Patent

logger = logging.getLogger(__name__)


def metadata_extractor(state: AgentState) -> AgentState:
    """
    Normalize and enrich metadata fields.
    This node enriches the Patent objects in-place (no new state key needed —
    the enriched patents are written back to 'filtered').
    """
    patents: List[Patent] = state.get("filtered", [])

    if not patents:
        return state

    logger.info("Extracting metadata for %d patents", len(patents))

    enriched = []
    for patent in patents:
        try:
            patent = _normalize_patent(patent)
        except Exception as e:
            logger.debug("Metadata normalization failed for %s: %s", patent.patent_id, e)
        enriched.append(patent)

    logger.info("Metadata extraction complete for %d patents", len(enriched))
    return {**state, "filtered": enriched}


def _normalize_patent(patent: Patent) -> Patent:
    """Normalize and clean patent metadata fields."""

    # Normalize patent ID format
    patent.patent_id = _normalize_patent_id(patent.patent_id)

    # Normalize dates to YYYY-MM-DD
    if patent.filing_date:
        patent.filing_date = _normalize_date(patent.filing_date)
    if patent.publication_date:
        patent.publication_date = _normalize_date(patent.publication_date)

    # Clean IPC codes
    if patent.ipc_codes:
        patent.ipc_codes = [_clean_ipc(c) for c in patent.ipc_codes if c]

    # Deduplicate applicant/inventor lists
    if patent.applicant:
        patent.applicant = list(dict.fromkeys(
            a.strip() for a in patent.applicant if a and a.strip()
        ))
    if patent.inventor:
        patent.inventor = list(dict.fromkeys(
            i.strip() for i in patent.inventor if i and i.strip()
        ))

    # Detect EPIC platform from title/abstract if not already flagged
    if not patent.epic_platform_flag:
        text = " ".join(filter(None, [
            patent.title_en, patent.title_zh,
            patent.abstract_en, patent.abstract_zh,
        ])).lower()
        patent.epic_platform_flag = any(
            kw in text for kw in ["epic", "850k", "methylationepic", "850,000"]
        )

    return patent


def _normalize_patent_id(pid: str) -> str:
    """Normalize patent ID to standard format."""
    pid = pid.strip().upper().replace(" ", "")
    # Remove trailing dots
    pid = pid.rstrip(".")
    return pid


def _normalize_date(date_str: str) -> str:
    """Normalize various date formats to YYYY-MM-DD."""
    if not date_str:
        return date_str
    date_str = str(date_str).strip()

    # Already YYYY-MM-DD
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        return date_str

    # YYYYMMDD
    if re.match(r"^\d{8}$", date_str):
        return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

    # YYYY/MM/DD
    m = re.match(r"^(\d{4})/(\d{2})/(\d{2})$", date_str)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

    # YYYY only
    if re.match(r"^\d{4}$", date_str):
        return f"{date_str}-01-01"

    return date_str


def _clean_ipc(code: str) -> str:
    """Clean and normalize IPC classification code."""
    code = code.strip().upper()
    # Remove extra spaces within code
    code = re.sub(r"\s+", "", code)
    return code
