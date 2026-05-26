"""
Multi-backend LLM client.
Supports: openai, anthropic, ollama
Configured via config.yaml llm section.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Unified LLM client supporting multiple providers.
    Provider and model are read from config at init time.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ):
        self.provider = provider.lower()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = self._init_client()

    def _init_client(self):
        if self.provider == "openai":
            from openai import OpenAI
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif self.provider == "ollama":
            from openai import OpenAI
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            return OpenAI(base_url=base_url, api_key="ollama")
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Synchronous completion call."""
        if self.provider in ("openai", "ollama"):
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content or ""
        elif self.provider == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text
        return ""

    def complete_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Completion that returns parsed JSON.
        Adds JSON instruction to system prompt automatically.
        """
        sys_with_json = system_prompt + "\n\nRespond ONLY with valid JSON. No markdown, no explanation."
        raw = self.complete(sys_with_json, user_prompt)
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip().rstrip("```").strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            logger.warning("JSON parse failed: %s\nRaw: %s", e, raw[:200])
            return {}

    def batch_complete(
        self,
        prompts: List[Dict[str, str]],
        batch_size: int = 10,
    ) -> List[str]:
        """
        Process a list of {system, user} prompt dicts.
        Returns list of response strings in same order.
        """
        results = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            for p in batch:
                try:
                    result = self.complete(p["system"], p["user"])
                    results.append(result)
                except Exception as e:
                    logger.error("LLM call failed: %s", e)
                    results.append("")
        return results


# ── Prompt templates ────────────────────────────────────────────────────────

RELEVANCE_SYSTEM = """You are a patent analyst specializing in DNA methylation technology.
Your task is to assess whether a patent is relevant to DNA methylation detection or diagnosis.

Score the patent from 0.0 to 1.0:
- 1.0: Directly about DNA methylation detection/diagnosis methods or platforms
- 0.7-0.9: Primarily about methylation with some other focus
- 0.4-0.6: Mentions methylation but not the main topic
- 0.0-0.3: Not about methylation detection

Also flag if the patent mentions Illumina EPIC / 850K / MethylationEPIC array."""

RELEVANCE_USER_TEMPLATE = """Patent ID: {patent_id}
Title: {title}
Abstract: {abstract}

Respond with JSON:
{{
  "score": <float 0.0-1.0>,
  "is_relevant": <bool>,
  "epic_platform": <bool>,
  "reasoning": "<one sentence>"
}}"""

TECH_EXTRACTION_SYSTEM = """You are a biomedical patent analyst specializing in DNA methylation technology.
Extract structured technical information from the patent text provided.
Be precise and only extract information explicitly stated in the text."""

TECH_EXTRACTION_USER_TEMPLATE = """Extract technical information from this patent:

Patent ID: {patent_id}
Title: {title}
Abstract: {abstract}
Claims: {claims}
Description (excerpt): {description}

Return JSON with this exact structure:
{{
  "detection_method": "<primary method: EPIC array|WGBS|RRBS|ddPCR|NGS|pyrosequencing|bisulfite PCR|other>",
  "platform_mentioned": ["<list of commercial platforms mentioned>"],
  "sample_type": "<blood|cfDNA|tissue|urine|FFPE|saliva|other>",
  "cancer_types": ["<list of cancer types mentioned>"],
  "methylation_sites": [
    {{
      "gene_name": "<gene>",
      "chromosome": "<chr>",
      "position": "<position if given>",
      "cpg_island": "<CpG island name if given>"
    }}
  ],
  "sensitivity": "<value or null>",
  "specificity": "<value or null>",
  "auc": "<value or null>",
  "key_claims": ["<claim 1>", "<claim 2>", "<claim 3>"],
  "epic_platform": <true if EPIC/850K/MethylationEPIC mentioned>
}}"""

KEYWORD_EXPANSION_SYSTEM = """You are a patent search expert specializing in DNA methylation technology.
Expand the given core keywords into a comprehensive search strategy."""

KEYWORD_EXPANSION_USER_TEMPLATE = """Core keywords: {keywords}

Generate a comprehensive patent search expansion. Return JSON:
{{
  "synonyms_en": ["<English synonyms and related terms>"],
  "synonyms_zh": ["<Chinese synonyms>"],
  "ipc_codes": ["<relevant IPC classification codes>"],
  "cpc_codes": ["<relevant CPC classification codes>"],
  "ops_query": "<OPS CQL query string using ti= ab= ipc= operators>",
  "google_query": "<Google Patents query string>",
  "zhhuanli_query": "<Chinese search query>"
}}

Focus on: DNA methylation detection, cancer diagnosis, methylation arrays (EPIC/450K),
bisulfite sequencing, cfDNA methylation, liquid biopsy methylation markers."""
