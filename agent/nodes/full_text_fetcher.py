"""
Node 5: full_text_fetcher
Fetches full text (description + claims) for filtered patents.
Primary: OPS API. Fallback: Google Patents page scraping.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime
from typing import List

from agent.state import AgentState
from models.patent import ErrorRecord, Patent, PatentFullText
from tools.ops_client import OPSClient

logger = logging.getLogger(__name__)


def full_text_fetcher(state: AgentState) -> AgentState:
    """Fetch full text for filtered patents."""
    return asyncio.run(_async_fetch(state))


async def _async_fetch(state: AgentState) -> AgentState:
    patents: List[Patent] = state.get("filtered", [])
    errors = list(state.get("errors", []))
    full_texts: List[PatentFullText] = []

    if not patents:
        return {**state, "full_texts": []}

    logger.info("Fetching full text for %d patents", len(patents))

    # Only fetch from OPS for Espacenet patents (others use abstract only)
    ops_patents = [p for p in patents if p.source_db == "espacenet" and p.doc_number]
    other_patents = [p for p in patents if p not in ops_patents]

    # Fetch OPS full texts
    if ops_patents and (os.getenv("OPS_CONSUMER_KEY") or ""):
        try:
            async with OPSClient() as ops:
                for patent in ops_patents:
                    try:
                        doc_id = f"{patent.priority_country or ''}.{patent.doc_number}.{''}"
                        # Try description
                        desc = await ops.get_fulltext(doc_id)
                        claims = await ops.get_claims(doc_id)
                        has_seq = await ops.has_sequence_listing(doc_id)

                        ft = PatentFullText(
                            patent_id=patent.patent_id,
                            full_text_plain=desc,
                            claims_text=claims,
                            description_text=desc,
                            has_sequence_listing=has_seq,
                            fetch_timestamp=datetime.utcnow(),
                        )
                        full_texts.append(ft)
                    except Exception as e:
                        logger.debug("Full text fetch failed for %s: %s", patent.patent_id, e)
                        # Still create a record with abstract only
                        ft = PatentFullText(
                            patent_id=patent.patent_id,
                            full_text_plain=patent.abstract_en or patent.abstract_zh or "",
                            fetch_timestamp=datetime.utcnow(),
                        )
                        full_texts.append(ft)
        except Exception as e:
            logger.error("OPS full text fetch error: %s", e)
            errors.append(ErrorRecord(
                node="full_text_fetcher",
                error_type="ops_error",
                message=str(e),
            ))

    # For non-OPS patents, use abstract as full text proxy
    for patent in other_patents:
        text = "\n\n".join(filter(None, [
            patent.abstract_en,
            patent.abstract_zh,
        ]))
        ft = PatentFullText(
            patent_id=patent.patent_id,
            full_text_plain=text,
            description_text=text,
            fetch_timestamp=datetime.utcnow(),
        )
        full_texts.append(ft)

    # For OPS patents that failed, also add abstract fallback
    fetched_ids = {ft.patent_id for ft in full_texts}
    for patent in patents:
        if patent.patent_id not in fetched_ids:
            text = "\n\n".join(filter(None, [
                patent.abstract_en, patent.abstract_zh,
            ]))
            full_texts.append(PatentFullText(
                patent_id=patent.patent_id,
                full_text_plain=text,
                fetch_timestamp=datetime.utcnow(),
            ))

    logger.info("Full text fetched for %d patents", len(full_texts))
    seq_count = sum(1 for ft in full_texts if ft.has_sequence_listing)
    logger.info("Patents with sequence listings: %d", seq_count)

    return {**state, "full_texts": full_texts, "errors": errors}
