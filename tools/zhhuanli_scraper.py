"""
专利汇 (zhhuanli.com) scraper using httpx + BeautifulSoup.
专利汇 aggregates Chinese patents and provides a searchable interface.
"""
from __future__ import annotations

import logging
import random
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlencode

import httpx
from bs4 import BeautifulSoup

from tools.rate_limiter import ScrapingDelay

logger = logging.getLogger(__name__)

ZHHUANLI_BASE = "https://www.zhhuanli.com"
ZHHUANLI_SEARCH = "https://www.zhhuanli.com/search"

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]


class ZhhuanliScraper:
    """
    Scraper for 专利汇 (zhhuanli.com).
    Primarily retrieves Chinese patent records.
    """

    def __init__(
        self,
        min_delay: float = 3.0,
        max_delay: float = 6.0,
        max_retries: int = 3,
    ):
        self.delay = ScrapingDelay(min_delay, max_delay)
        self.max_retries = max_retries
        self._session: Optional[httpx.Client] = None

    def __enter__(self):
        self._session = httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers=self._get_headers(),
        )
        return self

    def __exit__(self, *args):
        if self._session:
            self._session.close()

    def _get_headers(self) -> Dict[str, str]:
        return {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Referer": ZHHUANLI_BASE,
        }

    def search(
        self,
        query: str,
        max_results: int = 50,
        date_range: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search 专利汇 and return list of patent dicts.
        """
        results = []
        page = 1
        page_size = 10

        while len(results) < max_results:
            try:
                self.delay.wait_sync()
                params = {
                    "q": query,
                    "page": page,
                    "type": "patent",
                }
                resp = self._session.get(
                    ZHHUANLI_SEARCH,
                    params=params,
                    headers=self._get_headers(),
                )
                if resp.status_code != 200:
                    logger.warning("专利汇 returned status %s", resp.status_code)
                    break

                page_results = self._parse_search_page(resp.text)
                if not page_results:
                    logger.info("专利汇: no results on page %d, stopping", page)
                    break

                results.extend(page_results)
                page += 1

                if len(page_results) < page_size:
                    break

            except Exception as e:
                logger.error("专利汇 search error (page %d): %s", page, e)
                break

        return results[:max_results]

    def _parse_search_page(self, html: str) -> List[Dict[str, Any]]:
        """Parse 专利汇 search results HTML page."""
        results = []
        try:
            soup = BeautifulSoup(html, "lxml")

            # 专利汇 result items — adapt selectors to actual site structure
            items = soup.select(".patent-item, .result-item, article.patent")
            if not items:
                # Fallback: try generic list items
                items = soup.select("li.item, div.item, .search-result")

            for item in items:
                try:
                    patent = self._parse_result_item(item)
                    if patent and patent.get("patent_id"):
                        results.append(patent)
                except Exception as e:
                    logger.debug("Item parse error: %s", e)
                    continue

        except Exception as e:
            logger.debug("Page parse error: %s", e)

        return results

    def _parse_result_item(self, item) -> Dict[str, Any]:
        """Parse a single search result item."""
        patent: Dict[str, Any] = {}

        # Title
        title_el = item.select_one("h3, h2, .title, .patent-title")
        if title_el:
            patent["title_zh"] = title_el.get_text(strip=True)
            link = title_el.find("a")
            if link and link.get("href"):
                patent["source_url"] = ZHHUANLI_BASE + link["href"]

        # Patent number
        num_el = item.select_one(".patent-number, .pub-number, [class*='number']")
        if num_el:
            patent["patent_id"] = num_el.get_text(strip=True).replace(" ", "")
        elif patent.get("source_url"):
            # Extract from URL
            m = re.search(r"/patent/([A-Z]{2}\d+[A-Z]\d*)", patent.get("source_url", ""))
            if m:
                patent["patent_id"] = m.group(1)

        # Abstract
        abs_el = item.select_one(".abstract, .summary, p.desc")
        if abs_el:
            patent["abstract_zh"] = abs_el.get_text(strip=True)

        # Applicant
        app_el = item.select_one(".applicant, .assignee, [class*='applicant']")
        if app_el:
            patent["applicant"] = [app_el.get_text(strip=True)]

        # Dates
        date_els = item.select(".date, time, [class*='date']")
        for d in date_els:
            text = d.get_text(strip=True)
            if re.match(r"\d{4}-\d{2}-\d{2}", text):
                if "申请" in (d.get("class", [""])[0] if d.get("class") else ""):
                    patent["filing_date"] = text
                else:
                    patent["publication_date"] = text

        # IPC codes
        ipc_el = item.select_one(".ipc, [class*='ipc']")
        if ipc_el:
            patent["ipc_codes"] = [
                c.strip() for c in ipc_el.get_text().split(";") if c.strip()
            ]

        # Legal status
        status_el = item.select_one(".status, .legal-status")
        if status_el:
            patent["legal_status"] = status_el.get_text(strip=True)

        patent["priority_country"] = "CN"  # 专利汇 primarily CN patents
        return patent

    def get_patent_detail(self, patent_id: str, url: Optional[str] = None) -> Dict[str, Any]:
        """Fetch detail page for additional fields."""
        if not url:
            url = f"{ZHHUANLI_BASE}/patent/{patent_id}"
        try:
            self.delay.wait_sync()
            resp = self._session.get(url, headers=self._get_headers())
            if resp.status_code != 200:
                return {}
            soup = BeautifulSoup(resp.text, "lxml")

            detail: Dict[str, Any] = {}

            # Full abstract
            abs_el = soup.select_one(".abstract-content, #abstract")
            if abs_el:
                detail["abstract_zh"] = abs_el.get_text(strip=True)

            # Inventors
            inv_section = soup.select_one(".inventors, [class*='inventor']")
            if inv_section:
                detail["inventor"] = [
                    i.get_text(strip=True)
                    for i in inv_section.select("span, a")
                ]

            return detail
        except Exception as e:
            logger.debug("Detail fetch error for %s: %s", patent_id, e)
            return {}
