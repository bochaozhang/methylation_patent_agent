"""
Node 1: keyword_expander
Expands core keywords into IPC/CPC codes, synonyms, and query strings
for each data source.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from agent.state import AgentState, ExpandedKeywords
from tools.llm_client import LLMClient, KEYWORD_EXPANSION_SYSTEM, KEYWORD_EXPANSION_USER_TEMPLATE

logger = logging.getLogger(__name__)

# Hardcoded fallback expansion (used when LLM is unavailable)
DEFAULT_EXPANSION: ExpandedKeywords = {
    "synonyms_en": [
        "DNA methylation", "CpG methylation", "methylation detection",
        "methylation biomarker", "methylation array", "EPIC array",
        "MethylationEPIC", "850K array", "450K array", "bisulfite sequencing",
        "WGBS", "RRBS", "cfDNA methylation", "cell-free DNA methylation",
        "liquid biopsy methylation", "methylation cancer diagnosis",
        "epigenetic cancer marker", "methylation sequencing",
        "pyrosequencing methylation", "ddPCR methylation",
        "methylation-specific PCR", "MSP", "bisulfite PCR",
    ],
    "synonyms_zh": [
        "DNA甲基化", "CpG甲基化", "甲基化检测", "甲基化生物标志物",
        "甲基化芯片", "EPIC芯片", "亚硫酸氢盐测序", "全基因组甲基化测序",
        "液体活检甲基化", "游离DNA甲基化", "甲基化癌症诊断",
        "表观遗传癌症标志物", "甲基化特异性PCR",
    ],
    "ipc_codes": [
        "C12Q1/6886",   # Nucleic acid detection involving methylation
        "C12Q1/68",     # Measuring or testing processes involving nucleic acids
        "C12Q1/6827",   # Hybridisation assays
        "G01N33/574",   # Cancer diagnosis
        "C12N15/10",    # Nucleic acid isolation
        "G16B20/00",    # Bioinformatics
        "C12Q1/6876",   # Sequencing
    ],
    "cpc_codes": [
        "C12Q2600/154", # Methylation
        "C12Q2600/158", # Epigenetics
        "C12Q1/6886",
        "G01N33/574",
    ],
    "ops_query": (
        '(ti="methylation" OR ab="methylation") AND '
        '(ti="cancer" OR ti="tumor" OR ti="diagnosis" OR ab="cancer" OR ab="diagnosis") AND '
        'ipc="C12Q1/6886"'
    ),
    "google_query": (
        "DNA methylation cancer detection diagnosis EPIC array bisulfite sequencing"
    ),
    "zhhuanli_query": "DNA甲基化 癌症 检测 诊断 EPIC芯片",
}


def keyword_expander(state: AgentState) -> AgentState:
    """
    Expand core keywords using LLM + hardcoded fallback.
    Merges LLM output with default expansion for robustness.
    """
    config = state.get("query_config", {})
    core_keywords = config.get("core_keywords", [
        "DNA methylation", "EPIC array", "methylation cancer detection"
    ])

    logger.info("Expanding keywords: %s", core_keywords)

    # Try LLM expansion
    llm_expansion: Dict = {}
    try:
        from tools.llm_client import LLMClient
        import os
        if os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY"):
            llm = LLMClient()
            result = llm.complete_json(
                KEYWORD_EXPANSION_SYSTEM,
                KEYWORD_EXPANSION_USER_TEMPLATE.format(
                    keywords=", ".join(core_keywords)
                ),
            )
            if result and "ops_query" in result:
                llm_expansion = result
                logger.info("LLM keyword expansion successful")
    except Exception as e:
        logger.warning("LLM keyword expansion failed, using defaults: %s", e)

    # Merge LLM output with defaults
    expanded: ExpandedKeywords = {
        "synonyms_en": list(set(
            DEFAULT_EXPANSION["synonyms_en"]
            + llm_expansion.get("synonyms_en", [])
        )),
        "synonyms_zh": list(set(
            DEFAULT_EXPANSION["synonyms_zh"]
            + llm_expansion.get("synonyms_zh", [])
        )),
        "ipc_codes": list(set(
            DEFAULT_EXPANSION["ipc_codes"]
            + llm_expansion.get("ipc_codes", [])
        )),
        "cpc_codes": list(set(
            DEFAULT_EXPANSION["cpc_codes"]
            + llm_expansion.get("cpc_codes", [])
        )),
        "ops_query": llm_expansion.get("ops_query") or DEFAULT_EXPANSION["ops_query"],
        "google_query": llm_expansion.get("google_query") or DEFAULT_EXPANSION["google_query"],
        "zhhuanli_query": llm_expansion.get("zhhuanli_query") or DEFAULT_EXPANSION["zhhuanli_query"],
    }

    logger.info(
        "Expanded to %d EN synonyms, %d IPC codes",
        len(expanded["synonyms_en"]),
        len(expanded["ipc_codes"]),
    )

    return {**state, "expanded_keywords": expanded}
