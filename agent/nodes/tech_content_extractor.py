"""
Node 6b: tech_content_extractor
Uses LLM to extract structured technical content from patent full texts.
Extracts: methylation sites, detection method, sample type, cancer types,
performance metrics, key claims, EPIC platform flag.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

from agent.state import AgentState
from models.extraction import MethylationSite, TechExtraction
from models.patent import ErrorRecord, PatentFullText
from tools.llm_client import (
    LLMClient,
    TECH_EXTRACTION_SYSTEM,
    TECH_EXTRACTION_USER_TEMPLATE,
)

logger = logging.getLogger(__name__)

MAX_DESC_CHARS = 3000   # Truncate description to avoid token overflow
MAX_CLAIMS_CHARS = 2000


def tech_content_extractor(state: AgentState) -> AgentState:
    """Extract technical content from patent full texts using LLM."""
    patents = state.get("filtered", [])
    full_texts: List[PatentFullText] = state.get("full_texts", [])
    errors = list(state.get("errors", []))

    if not patents:
        return {**state, "extracted": []}

    # Build lookup: patent_id -> full_text
    ft_map: Dict[str, PatentFullText] = {ft.patent_id: ft for ft in full_texts}

    logger.info("Extracting technical content for %d patents", len(patents))

    has_llm = bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("OLLAMA_BASE_URL")
    )

    extractions: List[TechExtraction] = []

    if has_llm:
        try:
            llm = LLMClient()
            for patent in patents:
                try:
                    ft = ft_map.get(patent.patent_id)
                    desc = ""
                    claims = ""
                    if ft:
                        desc = (ft.description_text or ft.full_text_plain or "")[:MAX_DESC_CHARS]
                        claims = (ft.claims_text or "")[:MAX_CLAIMS_CHARS]

                    prompt = TECH_EXTRACTION_USER_TEMPLATE.format(
                        patent_id=patent.patent_id,
                        title=patent.title_en or patent.title_zh or "",
                        abstract=(patent.abstract_en or patent.abstract_zh or "")[:800],
                        claims=claims or "(not available)",
                        description=desc or "(not available)",
                    )

                    result = llm.complete_json(TECH_EXTRACTION_SYSTEM, prompt)

                    if result:
                        extraction = _parse_extraction(patent.patent_id, result, llm.model)
                        extractions.append(extraction)
                    else:
                        extractions.append(_fallback_extraction(patent))

                except Exception as e:
                    logger.warning("Extraction failed for %s: %s", patent.patent_id, e)
                    extractions.append(_fallback_extraction(patent))
                    errors.append(ErrorRecord(
                        node="tech_content_extractor",
                        patent_id=patent.patent_id,
                        error_type="llm_error",
                        message=str(e),
                    ))
        except Exception as e:
            logger.error("LLM init failed: %s — using fallback extraction", e)
            extractions = [_fallback_extraction(p) for p in patents]
    else:
        # No LLM: keyword-based extraction
        logger.info("No LLM available, using keyword-based extraction")
        for patent in patents:
            extractions.append(_keyword_extraction(patent, ft_map.get(patent.patent_id)))

    logger.info("Technical extraction complete: %d records", len(extractions))
    return {**state, "extracted": extractions, "errors": errors}


def _parse_extraction(patent_id: str, result: dict, model: str) -> TechExtraction:
    """Parse LLM JSON result into TechExtraction model."""
    sites = []
    for s in result.get("methylation_sites", []):
        if isinstance(s, dict):
            sites.append(MethylationSite(
                gene_name=s.get("gene_name"),
                chromosome=s.get("chromosome"),
                position=s.get("position"),
                cpg_island=s.get("cpg_island"),
            ))

    return TechExtraction(
        patent_id=patent_id,
        detection_method=result.get("detection_method"),
        platform_mentioned=result.get("platform_mentioned") or [],
        sample_type=result.get("sample_type"),
        cancer_types=result.get("cancer_types") or [],
        methylation_sites=sites,
        sensitivity=result.get("sensitivity"),
        specificity=result.get("specificity"),
        auc=result.get("auc"),
        key_claims=result.get("key_claims") or [],
        epic_platform=bool(result.get("epic_platform", False)),
        extraction_model=model,
        extraction_timestamp=datetime.utcnow(),
        raw_llm_response=str(result),
    )


def _fallback_extraction(patent) -> TechExtraction:
    """Minimal extraction when LLM fails."""
    return TechExtraction(
        patent_id=patent.patent_id,
        epic_platform=patent.epic_platform_flag,
        extraction_model="fallback",
        extraction_timestamp=datetime.utcnow(),
    )


def _keyword_extraction(patent, ft: Optional[PatentFullText]) -> TechExtraction:
    """Rule-based keyword extraction when no LLM is available."""
    text = " ".join(filter(None, [
        patent.title_en, patent.title_zh,
        patent.abstract_en, patent.abstract_zh,
        ft.full_text_plain if ft else "",
    ])).lower()

    # Detect method
    method = None
    for m, keywords in {
        "EPIC array": ["epic", "850k", "methylationepic"],
        "WGBS": ["wgbs", "whole genome bisulfite"],
        "RRBS": ["rrbs", "reduced representation"],
        "bisulfite sequencing": ["bisulfite sequencing", "bisulfite-seq"],
        "ddPCR": ["ddpcr", "droplet digital"],
        "NGS": ["next generation sequencing", "ngs"],
        "pyrosequencing": ["pyrosequencing"],
        "MSP": ["methylation-specific pcr", "msp"],
    }.items():
        if any(kw in text for kw in keywords):
            method = m
            break

    # Detect sample type
    sample = None
    for s, keywords in {
        "cfDNA": ["cfdna", "cell-free dna", "circulating dna"],
        "blood": ["blood", "plasma", "serum"],
        "tissue": ["tissue", "biopsy", "tumor tissue"],
        "urine": ["urine", "urinary"],
        "FFPE": ["ffpe", "formalin-fixed"],
    }.items():
        if any(kw in text for kw in keywords):
            sample = s
            break

    # Detect cancer types
    cancer_map = {
        "breast cancer": ["breast cancer", "breast tumor", "乳腺癌"],
        "lung cancer": ["lung cancer", "nsclc", "sclc", "肺癌"],
        "colorectal cancer": ["colorectal", "colon cancer", "rectal cancer", "结直肠癌"],
        "liver cancer": ["liver cancer", "hepatocellular", "hcc", "肝癌"],
        "cervical cancer": ["cervical cancer", "宫颈癌"],
        "prostate cancer": ["prostate cancer", "前列腺癌"],
        "gastric cancer": ["gastric cancer", "stomach cancer", "胃癌"],
        "pancreatic cancer": ["pancreatic cancer", "胰腺癌"],
    }
    cancer_types = [
        cancer for cancer, keywords in cancer_map.items()
        if any(kw in text for kw in keywords)
    ]

    epic = any(k in text for k in ["epic", "850k", "methylationepic"])

    return TechExtraction(
        patent_id=patent.patent_id,
        detection_method=method,
        sample_type=sample,
        cancer_types=cancer_types,
        epic_platform=epic,
        extraction_model="keyword_heuristic",
        extraction_timestamp=datetime.utcnow(),
    )
