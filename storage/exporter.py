"""
Data exporter: CSV and multi-sheet Excel output.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

from models.patent import Patent, SequenceFile
from models.extraction import TechExtraction

logger = logging.getLogger(__name__)

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output/")


class DataExporter:
    """Exports patent data to CSV and Excel formats."""

    def __init__(self, output_dir: str = OUTPUT_DIR):
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def _patents_to_df(self, patents: List[Patent]) -> pd.DataFrame:
        """Convert Patent list to DataFrame."""
        rows = []
        for p in patents:
            rows.append({
                "patent_id": p.patent_id,
                "source_db": p.source_db,
                "title_en": p.title_en or "",
                "title_zh": p.title_zh or "",
                "abstract_en": (p.abstract_en or "")[:500],
                "abstract_zh": (p.abstract_zh or "")[:500],
                "applicant": "; ".join(p.applicant or []),
                "inventor": "; ".join(p.inventor or []),
                "filing_date": p.filing_date or "",
                "publication_date": p.publication_date or "",
                "ipc_codes": "; ".join(p.ipc_codes or []),
                "priority_country": p.priority_country or "",
                "legal_status": p.legal_status or "",
                "family_id": p.family_id or "",
                "family_size": p.family_size or 1,
                "is_earliest_priority": p.is_earliest_priority,
                "dedup_method": p.dedup_method or "",
                "relevance_score": p.relevance_score,
                "epic_platform_flag": p.epic_platform_flag,
                "source_url": p.source_url or "",
            })
        return pd.DataFrame(rows)

    def _extractions_to_df(self, extractions: List[TechExtraction]) -> pd.DataFrame:
        """Convert TechExtraction list to DataFrame."""
        rows = []
        for e in extractions:
            rows.append({
                "patent_id": e.patent_id,
                "detection_method": e.detection_method or "",
                "platform_mentioned": "; ".join(e.platform_mentioned or []),
                "sample_type": e.sample_type or "",
                "cancer_types": "; ".join(e.cancer_types or []),
                "methylation_sites_count": len(e.methylation_sites),
                "methylation_genes": "; ".join(
                    s.gene_name for s in e.methylation_sites if s.gene_name
                ),
                "sensitivity": e.sensitivity or "",
                "specificity": e.specificity or "",
                "auc": e.auc or "",
                "key_claims": " | ".join(e.key_claims or []),
                "epic_platform": e.epic_platform,
                "extraction_model": e.extraction_model or "",
            })
        return pd.DataFrame(rows)

    def _sequences_to_df(self, seq_files: List[SequenceFile]) -> pd.DataFrame:
        """Convert SequenceFile list to DataFrame."""
        rows = []
        for sf in seq_files:
            for entry in sf.entries:
                rows.append({
                    "patent_id":   sf.patent_id,
                    "seq_id":      entry.seq_id,
                    "seq_type":    entry.seq_type,
                    "length":      entry.length,
                    "organism":    entry.organism or "",
                    "description": entry.description or "",
                    "sequence":    entry.sequence or "",
                    "format":      sf.format,
                    "file_path":   sf.file_path,
                })
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["patent_id", "seq_id", "seq_type", "length", "organism",
                     "description", "sequence", "format", "file_path"]
        )

    def export_csv(
        self,
        patents: List[Patent],
        extractions: List[TechExtraction],
        sequences: List[SequenceFile],
    ) -> str:
        """Export full merged CSV."""
        patents_df = self._patents_to_df(patents)
        extractions_df = self._extractions_to_df(extractions)

        if not patents_df.empty and not extractions_df.empty:
            merged = patents_df.merge(
                extractions_df, on="patent_id", how="left"
            )
        else:
            merged = patents_df

        csv_path = os.path.join(self.output_dir, "patents_full.csv")
        merged.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info("Exported CSV: %s (%d rows)", csv_path, len(merged))
        return csv_path

    def export_excel(
        self,
        patents: List[Patent],
        extractions: List[TechExtraction],
        sequences: List[SequenceFile],
    ) -> str:
        """Export multi-sheet Excel workbook."""
        excel_path = os.path.join(self.output_dir, "patents_summary.xlsx")

        patents_df = self._patents_to_df(patents)
        extractions_df = self._extractions_to_df(extractions)
        sequences_df = self._sequences_to_df(sequences)

        # Family summary sheet
        family_df = pd.DataFrame()
        if not patents_df.empty and "family_id" in patents_df.columns:
            family_df = (
                patents_df.groupby("family_id")
                .agg(
                    family_size=("patent_id", "count"),
                    patent_ids=("patent_id", lambda x: "; ".join(x)),
                    sources=("source_db", lambda x: "; ".join(set(x))),
                    earliest_filing=("filing_date", "min"),
                    countries=("priority_country", lambda x: "; ".join(set(x.dropna()))),
                )
                .reset_index()
                .sort_values("family_size", ascending=False)
            )

        # Overview stats sheet
        stats_data = {
            "Metric": [
                "Total patents retrieved",
                "Unique patent families",
                "EPIC platform patents",
                "Patents with tech extraction",
                "Sequence files downloaded",
                "Sources used",
            ],
            "Value": [
                len(patents),
                len(set(p.family_id for p in patents if p.family_id)),
                sum(1 for p in patents if p.epic_platform_flag),
                len(extractions),
                len(sequences),
                ", ".join(set(p.source_db for p in patents)),
            ],
        }
        stats_df = pd.DataFrame(stats_data)

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            stats_df.to_excel(writer, sheet_name="Overview", index=False)
            if not patents_df.empty:
                patents_df.to_excel(writer, sheet_name="Patents", index=False)
            if not extractions_df.empty:
                extractions_df.to_excel(writer, sheet_name="Tech_Extractions", index=False)
            if not family_df.empty:
                family_df.to_excel(writer, sheet_name="Patent_Families", index=False)
            if not sequences_df.empty:
                sequences_df.to_excel(writer, sheet_name="Sequences", index=False)

            # Auto-adjust column widths
            for sheet_name in writer.sheets:
                ws = writer.sheets[sheet_name]
                for col in ws.columns:
                    max_len = max(
                        (len(str(cell.value)) for cell in col if cell.value), default=10
                    )
                    ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 60)

        logger.info("Exported Excel: %s (%d sheets)", excel_path, 5)
        return excel_path
