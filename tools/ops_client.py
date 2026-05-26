"""
EPO Open Patent Services (OPS) API v3.2 client.

Handles:
- OAuth2 client_credentials token management (auto-refresh)
- CQL search with pagination
- Bibliographic data retrieval
- INPADOC family lookup
- Full-text retrieval
- Sequence listing detection & download
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from tools.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

OPS_BASE = "https://ops.epo.org/3.2/rest-services"
OPS_TOKEN_URL = "https://ops.epo.org/3.2/auth/accesstoken"


class OPSClient:
    """Async client for EPO OPS REST API v3.2."""

    def __init__(
        self,
        consumer_key: Optional[str] = None,
        consumer_secret: Optional[str] = None,
        rate_limit_per_minute: int = 30,
    ):
        self.consumer_key = consumer_key or os.getenv("OPS_CONSUMER_KEY", "")
        self.consumer_secret = consumer_secret or os.getenv("OPS_CONSUMER_SECRET", "")
        self._token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._rate_limiter = RateLimiter(rate_limit_per_minute)
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        self._client = httpx.AsyncClient(timeout=30.0)
        return self

    async def __aexit__(self, *args):
        if self._client:
            await self._client.aclose()

    # ── Authentication ──────────────────────────────────────

    async def _get_token(self) -> str:
        """Fetch or refresh OAuth2 access token."""
        if self._token and time.time() < self._token_expires_at - 60:
            return self._token

        if not self.consumer_key or not self.consumer_secret:
            raise ValueError(
                "OPS_CONSUMER_KEY and OPS_CONSUMER_SECRET must be set in .env"
            )

        credentials = base64.b64encode(
            f"{self.consumer_key}:{self.consumer_secret}".encode()
        ).decode()

        resp = await self._client.post(
            OPS_TOKEN_URL,
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"grant_type": "client_credentials"},
        )
        resp.raise_for_status()
        data = resp.json()
        self._token = data["access_token"]
        self._token_expires_at = time.time() + int(data.get("expires_in", 1200))
        logger.debug("OPS token refreshed, expires in %s s", data.get("expires_in"))
        return self._token

    async def _headers(self) -> Dict[str, str]:
        token = await self._get_token()
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

    # ── Search ──────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def search(
        self,
        cql_query: str,
        start: int = 1,
        rows: int = 25,
    ) -> Dict[str, Any]:
        """
        Search published-data endpoint.
        Returns raw OPS JSON response.
        """
        await self._rate_limiter.acquire()
        params = {
            "q": cql_query,
            "Range": f"{start}-{start + rows - 1}",
        }
        url = f"{OPS_BASE}/published-data/search/biblio"
        resp = await self._client.get(
            url,
            headers=await self._headers(),
            params=params,
        )
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        return resp.json()

    async def search_all(
        self,
        cql_query: str,
        max_results: int = 50,
        page_size: int = 25,
    ) -> List[Dict[str, Any]]:
        """Paginate through search results up to max_results."""
        all_results: List[Dict[str, Any]] = []
        start = 1
        while len(all_results) < max_results:
            rows = min(page_size, max_results - len(all_results))
            data = await self.search(cql_query, start=start, rows=rows)
            if not data:
                break
            results = self._extract_search_results(data)
            if not results:
                break
            all_results.extend(results)
            total = self._extract_total_count(data)
            if start + rows - 1 >= total:
                break
            start += rows
        return all_results[:max_results]

    def _extract_search_results(self, data: Dict) -> List[Dict]:
        """Parse OPS search response into list of biblio dicts."""
        try:
            ops = data.get("ops:world-patent-data", {})
            results = ops.get("ops:biblio-search", {}).get("ops:search-result", {})
            docs = results.get("ops:publication-reference", [])
            if isinstance(docs, dict):
                docs = [docs]
            return docs
        except Exception:
            return []

    def _extract_total_count(self, data: Dict) -> int:
        try:
            ops = data.get("ops:world-patent-data", {})
            search = ops.get("ops:biblio-search", {})
            return int(search.get("@total-result-count", 0))
        except Exception:
            return 0

    # ── Bibliographic data ──────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def get_biblio(self, doc_id: str, id_type: str = "publication") -> Dict:
        """
        Fetch bibliographic data for a single patent.
        doc_id: e.g. "EP.1234567.A1" (docdb format)
        """
        await self._rate_limiter.acquire()
        url = f"{OPS_BASE}/published-data/{id_type}/docdb/{doc_id}/biblio"
        resp = await self._client.get(url, headers=await self._headers())
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        return resp.json()

    # ── Family lookup ───────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def get_family(self, doc_id: str) -> Dict:
        """
        Fetch INPADOC family for a patent.
        Returns family members with their doc IDs.
        """
        await self._rate_limiter.acquire()
        url = f"{OPS_BASE}/family/publication/docdb/{doc_id}/biblio"
        resp = await self._client.get(url, headers=await self._headers())
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        return resp.json()

    def parse_family_id(self, family_data: Dict) -> Tuple[Optional[str], List[str]]:
        """
        Extract INPADOC family ID and member list from family response.
        Returns (family_id, [member_doc_ids])
        """
        try:
            wpd = family_data.get("ops:world-patent-data", {})
            families = wpd.get("ops:patent-family", {}).get("ops:family-member", [])
            if isinstance(families, dict):
                families = [families]
            members = []
            family_id = None
            for m in families:
                pub_ref = m.get("publication-reference", {})
                doc_id_info = pub_ref.get("document-id", {})
                if isinstance(doc_id_info, list):
                    doc_id_info = doc_id_info[0]
                country = doc_id_info.get("country", {}).get("$", "")
                doc_num = doc_id_info.get("doc-number", {}).get("$", "")
                kind = doc_id_info.get("kind", {}).get("$", "")
                if doc_num:
                    members.append(f"{country}{doc_num}{kind}")
                # Use first member's doc-number as family_id prefix
                if family_id is None and doc_num:
                    family_id = f"INPADOC-{doc_num}"
            return family_id, members
        except Exception as e:
            logger.debug("Family parse error: %s", e)
            return None, []

    # ── Full text ───────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def get_fulltext(self, doc_id: str) -> Optional[str]:
        """Fetch full text (description + claims) as plain text."""
        await self._rate_limiter.acquire()
        url = f"{OPS_BASE}/published-data/publication/docdb/{doc_id}/description"
        resp = await self._client.get(
            url,
            headers={**await self._headers(), "Accept": "text/html"},
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.text

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
    async def get_claims(self, doc_id: str) -> Optional[str]:
        """Fetch claims text."""
        await self._rate_limiter.acquire()
        url = f"{OPS_BASE}/published-data/publication/docdb/{doc_id}/claims"
        resp = await self._client.get(
            url,
            headers={**await self._headers(), "Accept": "text/html"},
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.text

    # ── Sequence listing ────────────────────────────────────

    async def has_sequence_listing(self, doc_id: str) -> bool:
        """Check if patent has a sequence listing attachment."""
        await self._rate_limiter.acquire()
        url = f"{OPS_BASE}/published-data/publication/docdb/{doc_id}/images"
        resp = await self._client.get(url, headers=await self._headers())
        if resp.status_code != 200:
            return False
        data = resp.json()
        # Look for sequence-listing in document sections
        try:
            sections = (
                data.get("ops:world-patent-data", {})
                .get("ops:document-inquiry", {})
                .get("ops:inquiry-result", {})
                .get("ops:document-instance", [])
            )
            if isinstance(sections, dict):
                sections = [sections]
            for s in sections:
                if "sequence" in str(s).lower():
                    return True
        except Exception:
            pass
        return False

    async def download_sequence_listing(
        self, doc_id: str, save_path: str
    ) -> Optional[str]:
        """Download sequence listing file (ST.25 .txt or ST.26 .xml)."""
        await self._rate_limiter.acquire()
        # Try ST.26 first (newer XML format)
        for fmt, ext in [("ST26", ".xml"), ("ST25", ".txt")]:
            url = f"{OPS_BASE}/published-data/publication/docdb/{doc_id}/sequence-listing/{fmt}"
            resp = await self._client.get(url, headers=await self._headers())
            if resp.status_code == 200:
                filepath = f"{save_path}/{doc_id.replace('.', '_')}{ext}"
                with open(filepath, "wb") as f:
                    f.write(resp.content)
                logger.info("Downloaded sequence listing: %s", filepath)
                return filepath
        return None

    # ── Utility ─────────────────────────────────────────────

    @staticmethod
    def parse_biblio_record(raw: Dict) -> Dict[str, Any]:
        """
        Parse a raw OPS bibliographic record into a flat dict.
        Handles the deeply nested OPS JSON structure.
        """
        result: Dict[str, Any] = {}
        try:
            # Navigate to exchange-document
            wpd = raw.get("ops:world-patent-data", raw)
            exch_docs = wpd.get("exchange-documents", {}).get("exchange-document", {})
            if isinstance(exch_docs, list):
                exch_doc = exch_docs[0]
            else:
                exch_doc = exch_docs

            result["country"] = exch_doc.get("@country", "")
            result["doc_number"] = exch_doc.get("@doc-number", "")
            result["kind"] = exch_doc.get("@kind", "")
            result["patent_id"] = (
                result["country"] + result["doc_number"] + result["kind"]
            )

            biblio = exch_doc.get("bibliographic-data", {})

            # Title
            titles = biblio.get("invention-title", [])
            if isinstance(titles, dict):
                titles = [titles]
            for t in titles:
                lang = t.get("@lang", "")
                text = t.get("$", "")
                if lang == "en":
                    result["title_en"] = text
                elif lang == "zh":
                    result["title_zh"] = text
            if "title_en" not in result and titles:
                result["title_en"] = titles[0].get("$", "")

            # Abstract
            abstracts = biblio.get("abstract", [])
            if isinstance(abstracts, dict):
                abstracts = [abstracts]
            for a in abstracts:
                lang = a.get("@lang", "")
                paras = a.get("p", [])
                if isinstance(paras, dict):
                    paras = [paras]
                text = " ".join(p.get("$", "") for p in paras)
                if lang == "en":
                    result["abstract_en"] = text
                elif lang == "zh":
                    result["abstract_zh"] = text

            # Dates
            pub_ref = biblio.get("publication-reference", {})
            doc_ids = pub_ref.get("document-id", [])
            if isinstance(doc_ids, dict):
                doc_ids = [doc_ids]
            for d in doc_ids:
                if d.get("@document-id-type") == "epodoc":
                    result["publication_date"] = d.get("date", {}).get("$", "")

            app_ref = biblio.get("application-reference", {})
            doc_ids2 = app_ref.get("document-id", [])
            if isinstance(doc_ids2, dict):
                doc_ids2 = [doc_ids2]
            for d in doc_ids2:
                if d.get("@document-id-type") == "epodoc":
                    result["filing_date"] = d.get("date", {}).get("$", "")

            # IPC codes
            ipc_section = biblio.get("classifications-ipcr", {})
            ipc_list = ipc_section.get("classification-ipcr", [])
            if isinstance(ipc_list, dict):
                ipc_list = [ipc_list]
            result["ipc_codes"] = [
                "".join([
                    c.get("section", {}).get("$", ""),
                    c.get("class", {}).get("$", ""),
                    c.get("subclass", {}).get("$", ""),
                    c.get("main-group", {}).get("$", ""),
                    "/",
                    c.get("subgroup", {}).get("$", ""),
                ]).strip()
                for c in ipc_list
            ]

            # Applicants
            parties = biblio.get("parties", {})
            applicants = parties.get("applicants", {}).get("applicant", [])
            if isinstance(applicants, dict):
                applicants = [applicants]
            result["applicant"] = [
                a.get("applicant-name", {}).get("name", {}).get("$", "")
                for a in applicants
                if a.get("@data-format") == "original"
            ]

            # Inventors
            inventors = parties.get("inventors", {}).get("inventor", [])
            if isinstance(inventors, dict):
                inventors = [inventors]
            result["inventor"] = [
                i.get("inventor-name", {}).get("name", {}).get("$", "")
                for i in inventors
                if i.get("@data-format") == "original"
            ]

            # Priority country
            priorities = biblio.get("priority-claims", {}).get("priority-claim", [])
            if isinstance(priorities, dict):
                priorities = [priorities]
            if priorities:
                result["priority_country"] = (
                    priorities[0].get("country", {}).get("$", "")
                )

        except Exception as e:
            logger.debug("Biblio parse error: %s", e)

        return result
