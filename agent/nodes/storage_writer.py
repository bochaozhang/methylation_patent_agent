"""
Node 8: storage_writer
Writes all extracted data to SQLite database and exports CSV/Excel.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import List

from agent.state import AgentState
from models.patent import RunMetadata
from storage.database import DatabaseManager
from storage.exporter import DataExporter

logger = logging.getLogger(__name__)


def storage_writer(state: AgentState) -> AgentState:
    """Write results to SQLite and export CSV/Excel."""
    patents = state.get("filtered", [])
    extracted = state.get("extracted", [])
    sequences = state.get("sequences", [])
    errors = state.get("errors", [])
    run_meta: RunMetadata = state.get("run_metadata")

    logger.info(
        "Writing to storage: %d patents, %d extractions, %d sequence files",
        len(patents), len(extracted), len(sequences),
    )

    try:
        db = DatabaseManager()
        db.init_db()

        # Write patents
        db.upsert_patents(patents)

        # Write tech extractions
        db.upsert_extractions(extracted)

        # Write sequences
        db.upsert_sequences(sequences)

        # Update run metadata
        if run_meta:
            run_meta.end_time = datetime.utcnow()
            run_meta.total_extracted = len(extracted)
            run_meta.total_sequences = len(sequences)
            run_meta.errors_count = len(errors)
            db.save_run_metadata(run_meta)

        logger.info("Database write complete")

    except Exception as e:
        logger.error("Database write failed: %s", e)

    # Export CSV and Excel
    try:
        exporter = DataExporter()
        csv_path = exporter.export_csv(patents, extracted, sequences)
        excel_path = exporter.export_excel(patents, extracted, sequences)
        logger.info("Exported CSV: %s", csv_path)
        logger.info("Exported Excel: %s", excel_path)
    except Exception as e:
        logger.error("Export failed: %s", e)

    return state
