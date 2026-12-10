"""Offline tests for the Squad tracker's merge rules, with a scripted fake LLM."""
import re

import pytest
from fastapi.testclient import TestClient

import app.editor as editor
import app.squad as squad
from app.main import app
from app.squad import Fact, Facts
from tests.test_api import fake_embed

BLANK = dict(club="", status="", reason="", expected_return="", move_type="", stage="", from_club="", to_club="",
             interested_clubs=[], fee="", detail="test")
FACTS = {  # what the fake LLM "reads" in each article
    "a1": [dict(person="Lamine Yamal", club="FC Barcelona", kind="availability", status="out", reason="injury")],
    "a2": [dict(person="Kilian Belazzoug", club="Rennes", kind="move", move_type="renewal", stage="done", to_club="Rennes")],
    "a3": [dict(person="Killian Belazzoug", kind="move", move_type="renewal", stage="done"),
           dict(person="Trey Nyoni", kind="move", move_type="renewal", stage="done")],
    "a4": [dict(person="Archie Brown", club="Fenerbahçe", kind="move", move_type="transfer", stage="medical",
                from_club="Fenerbahce", to_club="Liverpool", interested_clubs=["Manchester United"])],
    "a5": [dict(person="Yamal", club="Barcelona", kind="availability", status="back")],
}
TEXTS = {"a1": "Barça's Lamine Yamal was forced off with an injury.",
         "a2": "Kilian Belazzoug has extended his contract with Rennes.",
         "a3": "Killian Belazzoug and Trey Nyoni extended their contracts.",
         "a4": "Liverpool triggered Archie Brown's clause, beating Manchester United; Fenerbahçe agree.",
         "a5": "Yamal is fit again for Barcelona."}
CALLS = []


def fake_ask(system, user, schema):
    """Return the scripted facts of every article in the prompt, and count the calls."""
    CALLS.append(user)
    ids = re.findall(r'<article id="(\w+)">', user)
    return Facts(facts=[Fact(article_id=i, **{**BLANK, **f}) for i in ids for f in FACTS[i]])


@pytest.fixture
def client(monkeypatch):
    """A client with fake embeddings and the fake LLM."""
    monkeypatch.setattr(editor, "embed", fake_embed)
    monkeypatch.setattr(squad, "ask", fake_ask)
    CALLS.clear()
    return TestClient(app)


def load(c, *ids):
    """Replace the corpus with the given test articles."""
    c.put("/corpus", json={"articles": [{"id": i, "text": TEXTS[i]} for i in ids]})


def test_club_pages_and_merging(client):
    load(client, "a1", "a2", "a3", "a4")
    barca = client.get("/squad", params={"club": "Barça"}).json()  # nickname finds "FC Barcelona"
    assert [o["player"] for o in barca["out"]] == ["Lamine Yamal"]
    assert re.findall(r'id="(\w+)"', CALLS[-1]) == ["a1"]  # only the article mentioning the club was read
    overview = client.get("/squad").json()  # reads the remaining articles
    assert overview["unassigned"] == ["Trey Nyoni"] and overview["articles_not_read_yet"] == 0
    rennes = client.get("/squad", params={"club": "Rennes"}).json()
    belazzoug = rennes["moves"]["renewals"][0]
    assert belazzoug["person"] == "Kilian Belazzoug" and len(belazzoug["timeline"]) == 2  # two spellings, one person
    brown = client.get("/squad", params={"player": "Archie Brown"}).json()
    assert brown["move"]["stage"] == "medical" and brown["move"]["to"] == "Liverpool"
    assert client.get("/squad", params={"club": "Manchester United"}).json()["moves"]["incoming"][0]["person"] == "Archie Brown"
    assert client.get("/squad", params={"club": "Nowhere FC"}).status_code == 404


def test_latest_report_wins_and_articles_are_read_once(client):
    load(client, "a1", "a5")  # a5 says Yamal is fit again
    assert client.get("/squad", params={"club": "Barcelona"}).json()["out"] == []
    assert len(CALLS) == 1  # both articles read in one batch call
    client.get("/squad")
    assert len(CALLS) == 1  # nothing new to read: no second call
