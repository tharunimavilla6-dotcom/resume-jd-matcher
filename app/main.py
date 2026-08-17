from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import init_db, get_session, MatchRecord
from app.matcher import match_resume_to_jd


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Resume/JD Matcher", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MatchRequest(BaseModel):
    resume_text: str
    jd_text: str
    jd_title: str = ""


class MatchResponse(BaseModel):
    score: float
    embedding_backend: str
    matched_skills: list[str]
    missing_skills: list[str]
    suggested_bullets: list[str]


@app.post("/api/match", response_model=MatchResponse)
def match(req: MatchRequest, db: Session = Depends(get_session)):
    result = match_resume_to_jd(req.resume_text, req.jd_text)

    record = MatchRecord(
        jd_title=req.jd_title,
        resume_snippet=req.resume_text[:500],
        jd_snippet=req.jd_text[:500],
        score=result.score,
        matched_skills=",".join(result.matched_skills),
        missing_skills=",".join(result.missing_skills),
        embedding_backend=result.embedding_backend,
    )
    db.add(record)
    db.commit()

    return MatchResponse(
        score=result.score,
        embedding_backend=result.embedding_backend,
        matched_skills=result.matched_skills,
        missing_skills=result.missing_skills,
        suggested_bullets=result.suggested_bullets,
    )


@app.get("/api/history")
def history(db: Session = Depends(get_session)):
    records = db.query(MatchRecord).order_by(MatchRecord.created_at.desc()).limit(20).all()
    return [
        {
            "id": r.id,
            "jd_title": r.jd_title,
            "score": r.score,
            "matched_skills": r.matched_skills.split(",") if r.matched_skills else [],
            "missing_skills": r.missing_skills.split(",") if r.missing_skills else [],
            "embedding_backend": r.embedding_backend,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]


@app.get("/api/health")
def health():
    return {"status": "ok"}


# Serve the frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def root():
    return FileResponse("static/index.html")
