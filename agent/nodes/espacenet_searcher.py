"""
Node 2a: espacenet_searcher
Searches EPO Espacenet via OPS API and returns RawPatent records.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List

from agent.state import AgentState
from models.patent import ErrorRecord, RawPatent
from tools.ops_client import OPSClient

logger = logging.getLogger(__name__)


def espacenet_searcher(state: AgentState) -> AgentState:
    """Search Espacenet via OPS API."""
    return asyncio.run(_async_search(state))


async def _async_search(state: AgentState) -> AgentState:
    config = state.get("query_config", {})
    expanded = state.get("expanded_keywords", {})
    errors = list(state.get("errors", []))

    batch_size = config.get("batch_size_per_source", 50)
    ops_query = expanded.get("ops_query", "")

    if not ops_query:
        logger.warning("No OPS query available, skipping Espacenet")
        return state

    raw_results = list(state.get("raw_results", []))

    try:
        async with OPSClient() as ops:
            logger.info("Searching Espacenet: %s (max %d)", ops_query[:80], batch_size)
            raw_docs = await ops.search_all(
                cql_query=ops_query,
                max_results=batch_size,
                page_size=25,
            )
            logger.info("Espacenet returned %d raw docs", len(raw_docs))

            for doc in raw_docs:
                try:
                    # doc is a publication-reference dict from OPS search
                    doc_id_info = doc.get("document-id", {})
                    if isinstance(doc_id_info, list):
                        doc_id_info = doc_id_info[0]

                    country = doc_id_info.get("country", {}).get("$", "")
                    doc_num = doc_id_info.get("doc-number", {}).get("$", "")
                    kind = doc_id_info.get("kind", {}).get("$", "")
                    patent_id = f"{country}{doc_num}{kind}".strip()

                    if not patent_id:
                        continue

                    # Fetch full biblio for this patent
                    docdb_id = f"{country}.{doc_num}.{kind}"
                    biblio_raw = await ops.get_biblio(docdb_id)
                    biblio = OPSClient.parse_biblio_record(biblio_raw) if biblio_raw else {}

                    # Fetch family
                    family_id = None
                    family_members = []
                    try:
                        family_data = await ops.get_family(docdb_id)
                        family_id, family_members = ops.parse_family_id(family_data)
                    except Exception as fe:
                        logger.debug("Family fetch failed for %s: %s", patent_id, fe)

                    raw = RawPatent(
                        source_db="espacenet",
                        patent_id=patent_id,
                        doc_number=doc_num,
                        title_en=biblio.get("title_en"),
                        title_zh=biblio.get("title_zh"),
                        abstract_en=biblio.get("abstract_en"),
                        abstract_zh=biblio.get("abstract_zh"),
                        applicant=biblio.get("applicant") or [],
                        inventor=biblio.get("inventor") or [],
                        filing_date=biblio.get("filing_date"),
                        publication_date=biblio.get("publication_date"),
                        ipc_codes=biblio.get("ipc_codes") or [],
                        priority_country=biblio.get("priority_country"),
                        source_url=f"https://worldwide.espacenet.com/patent/search?q={patent_id}",
                        raw_family_ids=family_members,
                        fetch_timestamp=datetime.utcnow(),
                    )
                    raw_results.append(raw)

                except Exception as e:
                    logger.debug("Failed to process OPS doc: %s", e)
                    errors.append(ErrorRecord(
                        node="espacenet_searcher",
                        error_type="parse_error",
                        message=str(e),
                    ))

    except Exception as e:
        logger.error("Espacenet search failed: %s", e)
        errors.append(ErrorRecord(
            node="espacenet_searcher",
            error_type="search_error",
            message=str(e),
        ))

    logger.info("Espacenet: added %d patents to raw_results", len(raw_results))
    return {**state, "raw_results": raw_results, "errors": errors}
