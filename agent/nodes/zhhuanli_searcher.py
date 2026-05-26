"""
Node 2c: zhhuanli_searcher
Searches 专利汇 via web scraping and returns RawPatent records.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import List

from agent.state import AgentState
from models.patent import ErrorRecord, RawPatent
from tools.zhhuanli_scraper import ZhhuanliScraper

logger = logging.getLogger(__name__)


def zhhuanli_searcher(state: AgentState) -> AgentState:
    """Search 专利汇 via scraping."""
    config = state.get("query_config", {})
    expanded = state.get("expanded_keywords", {})
    errors = list(state.get("errors", []))

    batch_size = config.get("batch_size_per_source", 50)
    query = expanded.get("zhhuanli_query", "DNA甲基化 癌症 检测")

    raw_results = list(state.get("raw_results", []))

    try:
        with ZhhuanliScraper(min_delay=3.0, max_delay=6.0) as scraper:
            logger.info("Searching 专利汇: '%s' (max %d)", query, batch_size)
            results = scraper.search(query=query, max_results=batch_size)
            logger.info("专利汇 returned %d results", len(results))

            for r in results:
                try:
                    patent_id = r.get("patent_id", "").strip()
                    if not patent_id:
                        continue

                    applicant = r.get("applicant", [])
                    if isinstance(applicant, str):
                        applicant = [applicant] if applicant else []

                    raw = RawPatent(
                        source_db="zhhuanli",
                        patent_id=patent_id,
                        title_zh=r.get("title_zh"),
                        abstract_zh=r.get("abstract_zh"),
                        applicant=applicant,
                        inventor=r.get("inventor") or [],
                        filing_date=r.get("filing_date"),
                        publication_date=r.get("publication_date"),
                        ipc_codes=r.get("ipc_codes") or [],
                        priority_country=r.get("priority_country", "CN"),
                        legal_status=r.get("legal_status"),
                        source_url=r.get("source_url"),
                        raw_family_ids=[],
                        fetch_timestamp=datetime.utcnow(),
                    )
                    raw_results.append(raw)

                except Exception as e:
                    logger.debug("Failed to process 专利汇 result: %s", e)
                    errors.append(ErrorRecord(
                        node="zhhuanli_searcher",
                        error_type="parse_error",
                        message=str(e),
                    ))

    except Exception as e:
        logger.error("专利汇 search failed: %s", e)
        errors.append(ErrorRecord(
            node="zhhuanli_searcher",
            error_type="search_error",
            message=str(e),
        ))

    logger.info("专利汇: total raw_results now %d", len(raw_results))
    return {**state, "raw_results": raw_results, "errors": errors}
