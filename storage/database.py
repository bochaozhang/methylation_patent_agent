"""
SQLite database manager using SQLAlchemy ORM.
Tables: patents, tech_extractions, sequences, patent_families, run_logs
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer,
    String, Text, create_engine, text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from models.patent import Patent, RunMetadata, SequenceFile
from models.extraction import TechExtraction

logger = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "data/methylation_patents.db")


class Base(DeclarativeBase):
    pass


class PatentRecord(Base):
    __tablename__ = "patents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patent_id = Column(String(64), unique=True, nullable=False, index=True)
    source_db = Column(String(32))
    title_en = Column(Text)
    title_zh = Column(Text)
    abstract_en = Column(Text)
    abstract_zh = Column(Text)
    applicant = Column(Text)          # JSON list
    inventor = Column(Text)           # JSON list
    filing_date = Column(String(16))
    publication_date = Column(String(16))
    ipc_codes = Column(Text)          # JSON list
    cpc_codes = Column(Text)          # JSON list
    priority_country = Column(String(8))
    legal_status = Column(String(64))
    source_url = Column(Text)
    family_id = Column(String(64), index=True)
    family_size = Column(Integer)
    is_earliest_priority = Column(Boolean, default=False)
    family_members = Column(Text)     # JSON list
    dedup_method = Column(String(32))
    relevance_score = Column(Float)
    epic_platform_flag = Column(Boolean, default=False)
    fetch_timestamp = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)


class TechExtractionRecord(Base):
    __tablename__ = "tech_extractions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patent_id = Column(String(64), nullable=False, index=True)
    detection_method = Column(String(128))
    platform_mentioned = Column(Text)   # JSON list
    sample_type = Column(String(64))
    cancer_types = Column(Text)         # JSON list
    methylation_sites = Column(Text)    # JSON list of dicts
    sensitivity = Column(String(32))
    specificity = Column(String(32))
    auc = Column(String(32))
    key_claims = Column(Text)           # JSON list
    epic_platform = Column(Boolean, default=False)
    extraction_model = Column(String(64))
    extraction_timestamp = Column(DateTime)
    extraction_confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)


class SequenceRecord(Base):
    __tablename__ = "sequences"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patent_id = Column(String(64), nullable=False, index=True)
    seq_id = Column(String(32))
    seq_type = Column(String(8))
    length = Column(Integer)
    organism = Column(String(128))
    description = Column(Text)
    sequence_preview = Column(Text)    # First 200 chars
    format = Column(String(8))
    file_path = Column(Text)
    download_timestamp = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)


class RunLogRecord(Base):
    __tablename__ = "run_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(16), unique=True)
    start_time = Column(DateTime)
    end_time = Column(DateTime)
    total_raw = Column(Integer, default=0)
    total_after_dedup = Column(Integer, default=0)
    total_after_filter = Column(Integer, default=0)
    total_extracted = Column(Integer, default=0)
    total_sequences = Column(Integer, default=0)
    sources_used = Column(Text)        # JSON list
    errors_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    """Manages SQLite database operations."""

    def __init__(self, db_path: str = DB_PATH):
        import pathlib
        pathlib.Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def init_db(self):
        """Create all tables if they don't exist."""
        Base.metadata.create_all(self.engine)
        logger.info("Database initialized at %s", self.engine.url)

    def upsert_patents(self, patents: List[Patent]):
        """Insert or update patent records."""
        with self.SessionLocal() as session:
            for p in patents:
                existing = session.query(PatentRecord).filter_by(
                    patent_id=p.patent_id
                ).first()
                record = PatentRecord(
                    patent_id=p.patent_id,
                    source_db=p.source_db,
                    title_en=p.title_en,
                    title_zh=p.title_zh,
                    abstract_en=p.abstract_en,
                    abstract_zh=p.abstract_zh,
                    applicant=json.dumps(p.applicant or [], ensure_ascii=False),
                    inventor=json.dumps(p.inventor or [], ensure_ascii=False),
                    filing_date=p.filing_date,
                    publication_date=p.publication_date,
                    ipc_codes=json.dumps(p.ipc_codes or [], ensure_ascii=False),
                    cpc_codes=json.dumps(p.cpc_codes or [], ensure_ascii=False),
                    priority_country=p.priority_country,
                    legal_status=p.legal_status,
                    source_url=p.source_url,
                    family_id=p.family_id,
                    family_size=p.family_size,
                    is_earliest_priority=p.is_earliest_priority,
                    family_members=json.dumps(p.family_members or [], ensure_ascii=False),
                    dedup_method=p.dedup_method,
                    relevance_score=p.relevance_score,
                    epic_platform_flag=p.epic_platform_flag,
                    fetch_timestamp=p.fetch_timestamp,
                )
                if existing:
                    for col in PatentRecord.__table__.columns:
                        if col.name not in ("id", "created_at"):
                            setattr(existing, col.name, getattr(record, col.name))
                else:
                    session.add(record)
            session.commit()
        logger.info("Upserted %d patent records", len(patents))

    def upsert_extractions(self, extractions: List[TechExtraction]):
        """Insert or update tech extraction records."""
        with self.SessionLocal() as session:
            for e in extractions:
                existing = session.query(TechExtractionRecord).filter_by(
                    patent_id=e.patent_id
                ).first()
                record = TechExtractionRecord(
                    patent_id=e.patent_id,
                    detection_method=e.detection_method,
                    platform_mentioned=json.dumps(e.platform_mentioned, ensure_ascii=False),
                    sample_type=e.sample_type,
                    cancer_types=json.dumps(e.cancer_types, ensure_ascii=False),
                    methylation_sites=json.dumps(
                        [s.model_dump() for s in e.methylation_sites], ensure_ascii=False
                    ),
                    sensitivity=e.sensitivity,
                    specificity=e.specificity,
                    auc=e.auc,
                    key_claims=json.dumps(e.key_claims, ensure_ascii=False),
                    epic_platform=e.epic_platform,
                    extraction_model=e.extraction_model,
                    extraction_timestamp=e.extraction_timestamp,
                    extraction_confidence=e.extraction_confidence,
                )
                if existing:
                    for col in TechExtractionRecord.__table__.columns:
                        if col.name not in ("id", "created_at"):
                            setattr(existing, col.name, getattr(record, col.name))
                else:
                    session.add(record)
            session.commit()
        logger.info("Upserted %d extraction records", len(extractions))

    def upsert_sequences(self, seq_files: List[SequenceFile]):
        """Insert sequence records."""
        with self.SessionLocal() as session:
            for sf in seq_files:
                for entry in sf.entries:
                    record = SequenceRecord(
                        patent_id=sf.patent_id,
                        seq_id=entry.seq_id,
                        seq_type=entry.seq_type,
                        length=entry.length,
                        organism=entry.organism,
                        description=entry.description,
                        sequence_preview=entry.sequence,
                        format=sf.format,
                        file_path=sf.file_path,
                        download_timestamp=sf.download_timestamp,
                    )
                    session.add(record)
            session.commit()
        total = sum(len(sf.entries) for sf in seq_files)
        logger.info("Inserted %d sequence entries from %d files", total, len(seq_files))

    def save_run_metadata(self, meta: RunMetadata):
        """Save run metadata."""
        with self.SessionLocal() as session:
            record = RunLogRecord(
                run_id=meta.run_id,
                start_time=meta.start_time,
                end_time=meta.end_time,
                total_raw=meta.total_raw,
                total_after_dedup=meta.total_after_dedup,
                total_after_filter=meta.total_after_filter,
                total_extracted=meta.total_extracted,
                total_sequences=meta.total_sequences,
                sources_used=json.dumps(meta.sources_used),
                errors_count=meta.errors_count,
            )
            session.add(record)
            session.commit()
