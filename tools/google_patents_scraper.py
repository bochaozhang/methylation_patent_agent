"""
Google Patents scraper using httpx + BeautifulSoup.
Falls back gracefully when Playwright is unavailable.

Google Patents search URL format:
  https://patents.google.com/xhr/query?url=q%3D...&exp=&tags=
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlencode

import httpx
from bs4 import BeautifulSoup

from tools.rate_limiter import ScrapingDelay

logger = logging.getLogger(__name__)

GOOGLE_PATENTS_SEARCH = "https://patents.google.com/xhr/query"
GOOGLE_PATENTS_BASE = "https://patents.google.com"

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]


class GooglePatentsScraper:
    """
    Scrapes Google Patents search results.
    Uses the internal XHR API endpoint for structured JSON results.
    """

    def __init__(
        self,
        min_delay: float = 2.0,
        max_delay: float = 5.0,
        max_retries: int = 3,
        serpapi_key: Optional[str] = None,
    ):
        self.delay = ScrapingDelay(min_delay, max_delay)
        self.max_retries = max_retries
        self.serpapi_key = serpapi_key
        self._session: Optional[httpx.Client] = None

    def __enter__(self):
        self._session = httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": random.choice(USER_AGENTS)},
        )
        return self

    def __exit__(self, *args):
        if self._session:
            self._session.close()

    def _get_headers(self) -> Dict[str, str]:
        return {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://patents.google.com/",
            "X-Requested-With": "XMLHttpRequest",
        }

    def search(
        self,
        query: str,
        max_results: int = 50,
        date_range: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search Google Patents and return list of patent dicts.

        Args:
            query: search query string
            max_results: maximum number of results
            date_range: optional date filter e.g. "20200101,20251231"
        """
        if self.serpapi_key:
            return self._search_via_serpapi(query, max_results)
        return self._search_via_xhr(query, max_results, date_range)

    def _search_via_xhr(
        self,
        query: str,
        max_results: int,
        date_range: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Use Google Patents internal XHR endpoint."""
        results = []
        page = 0
        page_size = min(10, max_results)

        while len(results) < max_results:
            try:
                self.delay.wait_sync()
                params = {
                    "url": f"q={quote(query)}&num={page_size}&start={page * page_size}",
                    "exp": "",
                    "tags": "",
                }
                if date_range:
                    params["url"] += f"&before=priority:{date_range.split(',')[1]}&after=priority:{date_range.split(',')[0]}"

                resp = self._session.get(
                    GOOGLE_PATENTS_SEARCH,
                    params=params,
                    headers=self._get_headers(),
                )
                if resp.status_code != 200:
                    logger.warning("Google Patents XHR returned %s", resp.status_code)
                    break

                data = resp.json()
                patents = self._parse_xhr_response(data)
                if not patents:
                    break
                results.extend(patents)
                page += 1

                if len(patents) < page_size:
                    break

            except Exception as e:
                logger.error("Google Patents search error (page %d): %s", page, e)
                break

        return results[:max_results]

    def _parse_xhr_response(self, data: Dict) -> List[Dict[str, Any]]:
        """Parse Google Patents XHR JSON response."""
        results = []
        try:
            clusters = data.get("results", {}).get("cluster", [])
            for cluster in clusters:
                for result in cluster.get("result", []):
                    patent = result.get("patent", {})
                    if not patent:
                        continue
                    parsed = {
                        "patent_id": patent.get("publication_number", ""),
                        "title_en": patent.get("title", ""),
                        "abstract_en": patent.get("abstract", ""),
                        "filing_date": patent.get("filing_date", ""),
                        "publication_date": patent.get("publication_date", ""),
                        "applicant": patent.get("assignee", []),
                        "inventor": patent.get("inventor", []),
                        "ipc_codes": patent.get("ipc", []),
                        "priority_country": patent.get("country_code", ""),
                        "source_url": f"https://patents.google.com/patent/{patent.get('publication_number', '')}",
                        "raw_family_ids": [
                            m.get("publication_number", "")
                            for m in patent.get("family_id_list", [])
                        ],
                    }
                    if parsed["patent_id"]:
                        results.append(parsed)
        except Exception as e:
            logger.debug("XHR parse error: %s", e)
        return results

    def _search_via_serpapi(
        self, query: str, max_results: int
    ) -> List[Dict[str, Any]]:
        """Use SerpAPI for more reliable Google Patents access."""
        import os
        results = []
        start = 0
        while len(results) < max_results:
            try:
                self.delay.wait_sync()
                params = {
                    "engine": "google_patents",
                    "q": query,
                    "api_key": self.serpapi_key,
                    "start": start,
                    "num": min(10, max_results - len(results)),
                }
                resp = self._session.get(
                    "https://serpapi.com/search", params=params
                )
                resp.raise_for_status()
                data = resp.json()
                organic = data.get("organic_results", [])
                if not organic:
                    break
                for item in organic:
                    results.append({
                        "patent_id": item.get("patent_id", ""),
                        "title_en": item.get("title", ""),
                        "abstract_en": item.get("snippet", ""),
                        "filing_date": item.get("filing_date", ""),
                        "publication_date": item.get("publication_date", ""),
                        "applicant": [item.get("assignee", "")],
                        "inventor": item.get("inventor", []),
                        "ipc_codes": [],
                        "source_url": item.get("pdf", ""),
                        "raw_family_ids": [],
                    })
                start += len(organic)
                if len(organic) < 10:
                    break
            except Exception as e:
                logger.error("SerpAPI error: %s", e)
                break
        return results[:max_results]

    def get_patent_detail(self, patent_id: str) -> Dict[str, Any]:
        """Fetch detail page for a single patent to get family info."""
        try:
            self.delay.wait_sync()
            url = f"{GOOGLE_PATENTS_BASE}/patent/{patent_id}/en"
            resp = self._session.get(url, headers=self._get_headers())
            if resp.status_code != 200:
                return {}
            soup = BeautifulSoup(resp.text, "lxml")

            # Extract family members from the page
            family_section = soup.find("section", {"itemprop": "familyMembers"})
            family_ids = []
            if family_section:
                for link in family_section.find_all("a", href=True):
                    href = link["href"]
                    if "/patent/" in href:
                        fid = href.split("/patent/")[1].split("/")[0]
                        family_ids.append(fid)

            return {"raw_family_ids": family_ids}
        except Exception as e:
            logger.debug("Detail fetch error for %s: %s", patent_id, e)
            return {}
