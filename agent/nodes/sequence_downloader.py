"""
Node 7: sequence_downloader
Downloads ST.25/ST.26 sequence listing files for patents that have them.
Parses sequence entries and stores metadata.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from agent.state import AgentState
from models.patent import ErrorRecord, PatentFullText, SequenceEntry, SequenceFile
from tools.ops_client import OPSClient

logger = logging.getLogger(__name__)


def sequence_downloader(state: AgentState) -> AgentState:
    """Download sequence listings for patents that have them."""
    config = state.get("query_config", {})
    if config.get("skip_sequences", False):
        logger.info("Sequence download skipped (skip_sequences=True)")
        return {**state, "sequences": []}

    return asyncio.run(_async_download(state))


async def _async_download(state: AgentState) -> AgentState:
    full_texts: List[PatentFullText] = state.get("full_texts", [])
    patents = state.get("filtered", [])
    errors = list(state.get("errors", []))
    sequences: List[SequenceFile] = []

    # Only attempt download for patents with sequence listings
    seq_candidates = [ft for ft in full_texts if ft.has_sequence_listing]
    logger.info(
        "Sequence download: %d candidates out of %d patents",
        len(seq_candidates), len(full_texts),
    )

    if not seq_candidates:
        return {**state, "sequences": []}

    # Ensure output directory exists
    seq_dir = "data/sequences"
    Path(seq_dir).mkdir(parents=True, exist_ok=True)

    if not os.getenv("OPS_CONSUMER_KEY"):
        logger.warning("No OPS credentials — skipping sequence download")
        return {**state, "sequences": []}

    try:
        async with OPSClient() as ops:
            for ft in seq_candidates:
                patent_id = ft.patent_id
                # Find corresponding patent for doc_number
                patent = next((p for p in patents if p.patent_id == patent_id), None)
                if not patent or not patent.doc_number:
                    continue

                try:
                    patent_seq_dir = f"{seq_dir}/{patent_id.replace('/', '_')}"
                    Path(patent_seq_dir).mkdir(parents=True, exist_ok=True)

                    doc_id = f"{patent.priority_country or ''}.{patent.doc_number}."
                    filepath = await ops.download_sequence_listing(doc_id, patent_seq_dir)

                    if filepath:
                        entries, fmt = _parse_sequence_file(filepath)
                        seq_file = SequenceFile(
                            patent_id=patent_id,
                            format=fmt,
                            file_path=filepath,
                            entries=entries,
                            entry_count=len(entries),
                            download_timestamp=datetime.utcnow(),
                        )
                        sequences.append(seq_file)
                        logger.info(
                            "Downloaded %d sequences for %s", len(entries), patent_id
                        )

                except Exception as e:
                    logger.warning("Sequence download failed for %s: %s", patent_id, e)
                    errors.append(ErrorRecord(
                        node="sequence_downloader",
                        patent_id=patent_id,
                        error_type="download_error",
                        message=str(e),
                    ))

    except Exception as e:
        logger.error("Sequence downloader error: %s", e)
        errors.append(ErrorRecord(
            node="sequence_downloader",
            error_type="client_error",
            message=str(e),
        ))

    logger.info("Downloaded %d sequence files", len(sequences))
    return {**state, "sequences": sequences, "errors": errors}


def _parse_sequence_file(filepath: str) -> tuple[List[SequenceEntry], str]:
    """
    Parse ST.25 (.txt) or ST.26 (.xml) sequence listing file.
    Returns (entries, format_string).
    """
    entries: List[SequenceEntry] = []
    fmt = "ST.26" if filepath.endswith(".xml") else "ST.25"

    try:
        if fmt == "ST.25":
            entries = _parse_st25(filepath)
        else:
            entries = _parse_st26(filepath)
    except Exception as e:
        logger.warning("Sequence file parse error (%s): %s", filepath, e)

    return entries, fmt


def _parse_st25(filepath: str) -> List[SequenceEntry]:
    """Parse ST.25 format sequence listing (WIPO standard text format)."""
    entries = []
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        # ST.25 uses <210> for SEQ ID NO, <211> for length, <212> for type
        seq_blocks = re.split(r"<210>", content)[1:]  # Skip header
        for block in seq_blocks:
            try:
                seq_id_m = re.match(r"\s*(\d+)", block)
                seq_id = seq_id_m.group(1) if seq_id_m else "?"

                length_m = re.search(r"<211>\s*(\d+)", block)
                length = int(length_m.group(1)) if length_m else 0

                type_m = re.search(r"<212>\s*(\w+)", block)
                seq_type = type_m.group(1).upper() if type_m else "DNA"

                org_m = re.search(r"<213>\s*(.+)", block)
                organism = org_m.group(1).strip() if org_m else None

                # Extract sequence (after <400>)
                seq_m = re.search(r"<400>\s*\d*\s*\n([\s\S]+?)(?=<\d{3}>|$)", block)
                sequence = None
                if seq_m:
                    raw_seq = seq_m.group(1)
                    # Remove line numbers and spaces
                    sequence = re.sub(r"[\d\s]", "", raw_seq).upper()

                entries.append(SequenceEntry(
                    seq_id=seq_id,
                    seq_type=seq_type,
                    length=length,
                    organism=organism,
                    sequence=sequence[:200] if sequence else None,  # Truncate for storage
                ))
            except Exception:
                continue

    except Exception as e:
        logger.debug("ST.25 parse error: %s", e)

    return entries


def _parse_st26(filepath: str) -> List[SequenceEntry]:
    """Parse ST.26 format sequence listing (XML format)."""
    entries = []
    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(filepath)
        root = tree.getroot()

        # Handle namespace
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}")[0] + "}"

        for seq_el in root.findall(f".//{ns}SequenceData"):
            try:
                seq_id = seq_el.get("sequenceIDNumber", "?")
                mol_el = seq_el.find(f"{ns}INSDSeq")
                if mol_el is None:
                    continue

                length_el = mol_el.find(f"{ns}INSDSeq_length")
                length = int(length_el.text) if length_el is not None else 0

                mol_type_el = mol_el.find(f"{ns}INSDSeq_moltype")
                seq_type = mol_type_el.text.upper() if mol_type_el is not None else "DNA"

                org_el = mol_el.find(f"{ns}INSDSeq_organism")
                organism = org_el.text if org_el is not None else None

                seq_el2 = mol_el.find(f"{ns}INSDSeq_sequence")
                sequence = seq_el2.text.upper() if seq_el2 is not None else None

                entries.append(SequenceEntry(
                    seq_id=str(seq_id),
                    seq_type=seq_type,
                    length=length,
                    organism=organism,
                    sequence=sequence[:200] if sequence else None,
                ))
            except Exception:
                continue

    except Exception as e:
        logger.debug("ST.26 parse error: %s", e)

    return entries
