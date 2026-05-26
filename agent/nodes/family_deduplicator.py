"""
Node 3: family_deduplicator
Annotates all patents with INPADOC family IDs.
Strategy: full retention + family_id annotation (no records dropped).
Priority: OPS INPADOC > Google family list > TF-IDF title similarity.
"""
from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from agent.state import AgentState
from models.patent import ErrorRecord, Patent, RawPatent

logger = logging.getLogger(__name__)

TFIDF_SIMILARITY_THRESHOLD = 0.85


def family_deduplicator(state: AgentState) -> AgentState:
    """Annotate patents with family IDs using multi-tier strategy."""
    raw_results: List[RawPatent] = state.get("raw_results", [])
    errors = list(state.get("errors", []))

    if not raw_results:
        logger.warning("No raw results to deduplicate")
        return {**state, "deduplicated": []}

    logger.info("Deduplicating %d raw patents", len(raw_results))

    # Step 1: Build family map from raw_family_ids
    # patent_id -> family_id
    family_map: Dict[str, str] = {}
    # family_id -> set of patent_ids
    family_members_map: Dict[str, Set[str]] = defaultdict(set)

    for patent in raw_results:
        pid = patent.patent_id
        if patent.raw_family_ids:
            # Use first family member as family anchor
            anchor = sorted(patent.raw_family_ids)[0]
            fid = f"INPADOC-{_stable_hash(anchor)}"
            family_map[pid] = fid
            family_members_map[fid].add(pid)
            for member in patent.raw_family_ids:
                family_map[member] = fid
                family_members_map[fid].add(member)

    # Step 2: For patents without family info, try TF-IDF title similarity
    unassigned = [p for p in raw_results if p.patent_id not in family_map]
    if unassigned:
        logger.info("Running TF-IDF similarity for %d unassigned patents", len(unassigned))
        tfidf_groups = _tfidf_group(unassigned)
        for group in tfidf_groups:
            if len(group) > 1:
                anchor = sorted(group)[0]
                fid = f"TFIDF-{_stable_hash(anchor)}"
                for pid in group:
                    if pid not in family_map:
                        family_map[pid] = fid
                        family_members_map[fid].add(pid)

    # Step 3: Assign singleton family IDs to remaining patents
    for patent in raw_results:
        pid = patent.patent_id
        if pid not in family_map:
            fid = f"SINGLE-{_stable_hash(pid)}"
            family_map[pid] = fid
            family_members_map[fid].add(pid)

    # Step 4: Determine earliest priority within each family
    earliest_map: Dict[str, str] = {}  # family_id -> earliest patent_id
    for fid, members in family_members_map.items():
        member_patents = [p for p in raw_results if p.patent_id in members]
        if member_patents:
            # Sort by filing_date, earliest first
            sorted_members = sorted(
                member_patents,
                key=lambda p: p.filing_date or "9999-99-99",
            )
            earliest_map[fid] = sorted_members[0].patent_id

    # Step 5: Build Patent objects with family annotations
    deduplicated: List[Patent] = []
    for raw in raw_results:
        pid = raw.patent_id
        fid = family_map.get(pid, f"SINGLE-{_stable_hash(pid)}")
        members = list(family_members_map.get(fid, {pid}))
        is_earliest = earliest_map.get(fid) == pid

        # Determine dedup method
        if raw.raw_family_ids:
            dedup_method = "inpadoc" if "INPADOC" in fid else "google_family"
        elif "TFIDF" in fid:
            dedup_method = "tfidf"
        else:
            dedup_method = "singleton"

        patent = Patent(
            **raw.model_dump(),
            family_id=fid,
            family_size=len(members),
            is_earliest_priority=is_earliest,
            family_members=[m for m in members if m != pid],
            dedup_method=dedup_method,
        )
        deduplicated.append(patent)

    # Count unique families
    unique_families = len(set(p.family_id for p in deduplicated))
    logger.info(
        "Deduplication complete: %d patents in %d families",
        len(deduplicated),
        unique_families,
    )

    return {**state, "deduplicated": deduplicated, "errors": errors}


def _stable_hash(s: str) -> str:
    """Return a short stable hash of a string."""
    return hashlib.md5(s.encode()).hexdigest()[:10]


def _tfidf_group(patents: List[RawPatent]) -> List[List[str]]:
    """
    Group patents by title similarity using TF-IDF cosine similarity.
    Returns list of groups (each group is a list of patent_ids).
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        titles = []
        ids = []
        for p in patents:
            title = p.title_en or p.title_zh or ""
            if title:
                titles.append(title)
                ids.append(p.patent_id)

        if len(titles) < 2:
            return [[p.patent_id] for p in patents]

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf_matrix = vectorizer.fit_transform(titles)
        sim_matrix = cosine_similarity(tfidf_matrix)

        # Union-Find grouping
        parent = {pid: pid for pid in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            parent[find(x)] = find(y)

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if sim_matrix[i, j] >= TFIDF_SIMILARITY_THRESHOLD:
                    union(ids[i], ids[j])

        groups: Dict[str, List[str]] = defaultdict(list)
        for pid in ids:
            groups[find(pid)].append(pid)

        return list(groups.values())

    except ImportError:
        logger.warning("scikit-learn not available, skipping TF-IDF grouping")
        return [[p.patent_id] for p in patents]
    except Exception as e:
        logger.warning("TF-IDF grouping failed: %s", e)
        return [[p.patent_id] for p in patents]
