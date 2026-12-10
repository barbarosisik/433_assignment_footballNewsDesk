"""FastAPI service: the brief's endpoints over one in-memory news desk."""
import csv
import os
import threading

from dotenv import load_dotenv

load_dotenv()  # read .env before the app modules read their settings

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from openai import APIConnectionError, APIStatusError  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app.editor import Desk  # noqa: E402
from app.squad import squad  # noqa: E402


class Text(BaseModel):
    """Body of POST /dedup."""
    text: str = Field(min_length=1)


class Article(Text):
    """Body of POST /publish, and one article in PUT /corpus."""
    id: str = Field(min_length=1)


class Corpus(BaseModel):
    """Body of PUT /corpus."""
    articles: list[Article]


app = FastAPI(title="Football news desk")
LOCK = threading.Lock()  # one request at a time, so /publish keeps arrival order
desk = None


@app.exception_handler(APIConnectionError)
@app.exception_handler(APIStatusError)
def unavailable(request, exc):
    """Every model is rate-limited or failing: answer with a clear 503 instead of a server error."""
    return JSONResponse(status_code=503, content={"detail": "No LLM provider is available right now. Please retry later."})


def get_desk():
    """Return the desk, loading the starting corpus (CORPUS_PATH) on first use."""
    global desk
    if desk is None:
        with open(os.getenv("CORPUS_PATH", "data/news.csv"), newline="", encoding="utf-8") as f:
            desk = Desk(list(csv.DictReader(f)))
    return desk


@app.put("/corpus")
def put_corpus(body: Corpus):
    """Replace all published articles."""
    global desk
    ids = [a.id for a in body.articles]
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "article ids must be unique")
    with LOCK:
        desk = Desk([a.model_dump() for a in body.articles])
    return {"count": len(ids)}


@app.get("/corpus")
def get_corpus():
    """Show the current articles and their earlier versions."""
    with LOCK:
        d = get_desk()
        return {"articles": [{"id": i, "text": d.text[i], "versions": d.history[i]} for i in d.ids]}


@app.post("/dedup")
def dedup(body: Text):
    """Task 1: {"is_duplicate": bool, "matched_ids": [...]}."""
    with LOCK:
        return get_desk().dedup(body.text)


@app.post("/publish")
def publish(body: Article):
    """Task 2: {"decision": "publish" | "update" | "skip", "matched_ids": [...]}."""
    with LOCK:
        return get_desk().publish(body.id, body.text)


@app.get("/squad")
def squad_view(club: str | None = None, player: str | None = None):
    """Feature, the Squad tracker: every club with counts, ?club=<name> for one club's page, or ?player=<name>."""
    with LOCK:
        result = squad(get_desk(), club, player)
    if result is None:
        raise HTTPException(404, "no squad news for that club or player")
    return result
