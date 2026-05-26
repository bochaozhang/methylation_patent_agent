"""
Node 2b: google_patent_searcher
Searches Google Patents via web scraping and returns RawPatent records.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import List

from agent.state import AgentState
from models.patent import ErrorRecord, RawPatent
from tools.google_patents_scraper import GooglePatentsScraper

logger = logging.getLogger(__name__)


def google_patent_searcher(state: AgentState) -> AgentState:
    """Search Google Patents via scraping."""
    config = state.get("query_config", {})
    expanded = state.get("expanded_keywords", {})
    errors = list(state.get("errors", []))

    batch_size = config.get("batch_size_per_source", 50)
    query = expanded.get("google_query", "DNA methylation cancer detection")
    time_range = config.get("time_range")

    raw_results = list(state.get("raw_results", []))
    serpapi_key = os.getenv("SERPAPI_KEY")

    try:
        with GooglePatentsScraper(
            min_delay=2.0,
            max_delay=5.0,
            serpapi_key=serpapi_key,
        ) as scraper:
            logger.info("Searching Google Patents: '%s' (max %d)", query[:60], batch_size)
            results = scraper.search(
                query=query,
                max_results=batch_size,
                date_range=time_range,
            )
            logger.info("Google Patents returned %d results", len(results))

            for r in results:
                try:
                    patent_id = r.get("patent_id", "").strip()
                    if not patent_id:
                        continue

                    # Normalize applicant/inventor to list
                    applicant = r.get("applicant", [])
                    if isinstance(applicant, str):
                        applicant = [applicant] if applicant else []

                    inventor = r.get("inventor", [])
                    if isinstance(inventor, str):
                        inventor = [inventor] if inventor else []

                    raw = RawPatent(
                        source_db="google_patents",
                        patent_id=patent_id,
                        title_en=r.get("title_en"),
                        abstract_en=r.get("abstract_en"),
                        applicant=applicant,
                        inventor=inventor,
                        filing_date=r.get("filing_date"),
                        publication_date=r.get("publication_date"),
                        ipc_codes=r.get("ipc_codes") or [],
                        priority_country=r.get("priority_country"),
                        source_url=r.get("source_url"),
                        raw_family_ids=r.get("raw_family_ids") or [],
                        fetch_timestamp=datetime.utcnow(),
                    )
                    raw_results.append(raw)

                except Exception as e:
                    logger.debug("Failed to process Google Patents result: %s", e)
                    errors.append(ErrorRecord(
                        node="google_patent_searcher",
                        error_type="parse_error",
                        message=str(e),
                    ))

    except Exception as e:
        logger.error("Google Patents search failed: %s", e)
        errors.append(ErrorRecord(
            node="google_patent_searcher",
            error_type="search_error",
            message=str(e),
        ))

    logger.info("Google Patents: total raw_results now %d", len(raw_results))
    return {**state, "raw_results": raw_results, "errors": errors}
