# Resume / JD Matcher

A tool that scores how well a resume matches a job description, breaks down
matched vs. missing skills, and suggests targeted edits — built while running
my own job search, and used on real postings.

## Why this exists

Applying at scale means constantly asking "is this JD even a fit, and what
should I change on my resume before I apply?" This automates that check:
paste a resume and a JD, get a fit score, a skills-gap breakdown, and
concrete suggestions — plus a history of every match so I can see patterns
across the postings I'm applying to.

## Architecture

```
┌─────────────┐      POST /api/match      ┌──────────────┐
│  Frontend   │ ────────────────────────▶ │   FastAPI    │
│ (vanilla JS)│ ◀──────────────────────── │   backend    │
└─────────────┘        JSON response       └──────┬───────┘
                                                    │
                              ┌─────────────────────┼─────────────────────┐
                              ▼                     ▼                     ▼
                     ┌────────────────┐   ┌──────────────────┐   ┌──────────────┐
                     │ Embedding layer│   │  Skill taxonomy   │   │   SQLite     │
                     │ OpenAI or      │   │  keyword matcher  │   │ match history│
                     │ local TF-IDF   │   │  (gap analysis)   │   │  (SQLAlchemy)│
                     └────────────────┘   └──────────────────┘   └──────────────┘
```

**Matching pipeline:** resume text and JD text are embedded, then compared
with cosine similarity to produce a 0–100 fit score. Separately, both texts
are scanned against a curated skill taxonomy (~90 terms across languages,
cloud/infra, data/ML, and practices) to compute matched vs. missing skills —
this gives an *explainable* signal alongside the similarity score, since a
single cosine number alone doesn't tell you *why* something scored the way
it did.

**Embedding backend is pluggable by design.** If `OPENAI_API_KEY` is set,
the app uses OpenAI's `text-embedding-3-small`. If not, it falls back to a
local TF-IDF vectorizer (scikit-learn) — so the whole app runs and is fully
demoable with zero API cost and no network dependency. This was a deliberate
choice: it decouples "does the matching pipeline work" from "which embedding
model backs it."

**Suggestions are template-based**, generated from the matched/missing skill
sets rather than a raw LLM call — deterministic, free to run, and easy to
test. Swapping in an LLM call here (e.g. to draft full bullet rewrites) is
a natural next step and the code is structured so that's a localized change
in `matcher.py`.

**Storage:** SQLite via SQLAlchemy. The ORM layer means swapping to Postgres
for a hosted deployment is a one-line `DATABASE_URL` change, not a rewrite.

## Stack

- **Backend:** FastAPI, Python
- **Matching:** scikit-learn (TF-IDF + cosine similarity), optional OpenAI embeddings
- **Storage:** SQLite + SQLAlchemy
- **Frontend:** Vanilla HTML/CSS/JS (no build step, single file)

## Running locally

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Optional — enables real embeddings instead of the local TF-IDF fallback
export OPENAI_API_KEY=sk-...

uvicorn app.main:app --reload
```

Then open http://localhost:8000

## API

`POST /api/match`
```json
{
  "resume_text": "...",
  "jd_text": "...",
  "jd_title": "optional"
}
```
Returns fit score, matched/missing skills, and suggested edits.

`GET /api/history` — last 20 matches, persisted across restarts.

## Known limitations / next steps

- Skill taxonomy is a fixed keyword list, not a trained extractor — misses
  skills phrased in ways the list doesn't anticipate. A learned NER model
  or a maintained skills ontology (ESCO / LinkedIn Skills Graph) would
  generalize better.
- TF-IDF fallback captures lexical overlap, not semantic similarity — two
  resumes describing the same skill in different words will score lower
  than they should without the OpenAI backend enabled.
- No resume/JD file upload yet (PDF/DOCX parsing) — currently paste-only.
- Suggestions are template-based; an LLM-drafted rewrite would be more
  specific but adds cost and latency per request.

## Project 2 (in progress)

A companion project — an AI incident triage assistant using RAG over a
Kafka-fed log stream — is being built as a second, infra-focused piece of
this portfolio. See the sibling repo `ai-incident-triage-assistant`.
