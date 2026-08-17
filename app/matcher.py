"""
Core matching logic: turns (resume_text, jd_text) into a similarity score,
a skills-gap breakdown, and suggested bullet rewrites.

Embedding backend is pluggable:
  - If OPENAI_API_KEY is set, uses OpenAI's text-embedding-3-small.
  - Otherwise falls back to a local TF-IDF vectorizer (scikit-learn),
    so the app runs fully offline with zero API cost during development.

This split is a deliberate design choice worth explaining in interviews:
it decouples "does the matching pipeline work" from "which embedding
model backs it", and keeps the project runnable without any paid API.
"""
import os
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.skills import extract_skills

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

_openai_client = None
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception:
        _openai_client = None


def _embed_openai(texts: list[str]) -> np.ndarray:
    resp = _openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return np.array([d.embedding for d in resp.data])


def _embed_tfidf(texts: list[str]) -> np.ndarray:
    vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
    matrix = vectorizer.fit_transform(texts)
    return matrix.toarray()


def embed_texts(texts: list[str]) -> np.ndarray:
    if _openai_client is not None:
        return _embed_openai(texts)
    return _embed_tfidf(texts)


@dataclass
class MatchResult:
    score: float                 # 0-100
    embedding_backend: str
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    suggested_bullets: list[str] = field(default_factory=list)


def _generate_bullet_suggestions(missing: set[str], matched: set[str]) -> list[str]:
    """Template-based rewrite suggestions.

    If an OpenAI key is configured this could be swapped for an LLM call
    that drafts real prose; the template fallback keeps the feature usable
    with zero API cost, and keeps output deterministic for testing.
    """
    suggestions = []
    if missing:
        top_missing = sorted(missing)[:3]
        suggestions.append(
            "Consider adding a bullet that surfaces experience with: "
            + ", ".join(top_missing)
            + " — even a project or coursework reference helps ATS keyword matching."
        )
    if matched:
        top_matched = sorted(matched)[:3]
        suggestions.append(
            "Lead with a quantified bullet on "
            + ", ".join(top_matched)
            + " near the top of your resume — these directly match the JD's core requirements."
        )
    if not suggestions:
        suggestions.append("No strong keyword signal found in either document — try adding more detail to both.")
    return suggestions


def match_resume_to_jd(resume_text: str, jd_text: str) -> MatchResult:
    embeddings = embed_texts([resume_text, jd_text])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    score = round(float(np.clip(sim, 0, 1)) * 100, 1)

    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)

    backend = "openai:text-embedding-3-small" if _openai_client else "local:tfidf"

    return MatchResult(
        score=score,
        embedding_backend=backend,
        matched_skills=matched,
        missing_skills=missing,
        suggested_bullets=_generate_bullet_suggestions(set(missing), set(matched)),
    )
