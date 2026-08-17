"""
SQLite persistence for match history. SQLAlchemy is used so swapping to
Postgres later (e.g. for a cloud deploy) is a one-line change to
DATABASE_URL rather than a rewrite.
"""
import datetime
import os

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/matches.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class MatchRecord(Base):
    __tablename__ = "matches"

    id = Column(Integer, primary_key=True, index=True)
    jd_title = Column(String, default="")
    resume_snippet = Column(Text)
    jd_snippet = Column(Text)
    score = Column(Float)
    matched_skills = Column(Text)   # comma-separated
    missing_skills = Column(Text)   # comma-separated
    embedding_backend = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


def init_db():
    os.makedirs("data", exist_ok=True)
    Base.metadata.create_all(bind=engine)


def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
