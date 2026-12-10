"""Offline tests: a fake embedder and a scripted fake LLM replace OpenAI."""
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.editor as editor
from app.editor import Judgement
from app.main import app

CORPUS = {"articles": [
    {"id": "a1", "text": "Yamal was **forced off** with a hamstring injury.[1]"},
    {"id": "a2", "text": "Bremen are in talks with West Ham to sign Fullkrug."}]}
REPLY = {}  # what the fake LLM answers next


def fake_embed(texts):
    """Bag-of-words vectors: texts sharing words are similar."""
    rows = np.zeros((len(texts), 64))
    # One row per text; each word adds weight to one hashed dimension.
    for r, t in enumerate(texts):
        for w in t.lower().split():
            rows[r, zlib.crc32(w.encode()) % 64] += 1
    return rows.tolist()


def fake_ask(system, user, schema):
    """Scripted LLM answer; fails the test if the LLM is used unexpectedly."""
    assert REPLY, "the LLM should not have been called"
    return Judgement(**{"update_line": "", "reason": "test", **REPLY})


@pytest.fixture
def api(monkeypatch):
    """A client on a fresh two-article corpus, with OpenAI replaced by fakes."""
    monkeypatch.setattr(editor, "embed", fake_embed)
    monkeypatch.setattr(editor, "ask", fake_ask)
    monkeypatch.delenv("NEW_THRESHOLD", raising=False)
    REPLY.clear()
    c = TestClient(app)
    assert c.put("/corpus", json=CORPUS).json() == {"count": 2}
    return c


def texts(c):
    """Current corpus as {id: text}."""
    return {a["id"]: a["text"] for a in c.get("/corpus").json()["articles"]}


def test_duplicate_ids_rejected(api):
    assert api.put("/corpus", json={"articles": [CORPUS["articles"][0]] * 2}).status_code == 422


def test_exact_copy_needs_no_llm(api):
    # Same text without markdown/citations is an exact copy after cleaning.
    assert api.post("/dedup", json={"text": "Yamal was forced off  with a hamstring injury."}).json() == \
        {"is_duplicate": True, "matched_ids": ["a1"]}


def test_publish_new_adds_article(api):
    REPLY.update(relation="new", matched_ids=[])
    assert api.post("/publish", json={"id": "x1", "text": "Courtois hurt a finger."}).json() == \
        {"decision": "publish", "matched_ids": []}
    assert texts(api)["x1"] == "Courtois hurt a finger."


def test_update_prepends_line_and_keeps_version(api):
    REPLY.update(relation="update", matched_ids=["a1"], update_line="Scans show a tear.")
    assert api.post("/publish", json={"id": "x2", "text": "Scans: Yamal has a tear."}).json() == \
        {"decision": "update", "matched_ids": ["a1"]}
    new = api.get("/corpus").json()["articles"][0]
    assert new["text"].startswith("Update: Scans show a tear.\n\nYamal was forced off")
    assert new["versions"] == ["Yamal was forced off with a hamstring injury."]
    assert "x2" not in texts(api)


def test_conflict_skips_and_changes_nothing(api):
    before = texts(api)
    REPLY.update(relation="conflict", matched_ids=["a2"])
    assert api.post("/publish", json={"id": "x3", "text": "Bremen sign Fullkrug."}).json() == \
        {"decision": "skip", "matched_ids": ["a2"]}
    assert api.post("/dedup", json={"text": "Bremen sign Fullkrug."}).json() == \
        {"is_duplicate": False, "matched_ids": []}
    assert texts(api) == before


def test_invented_ids_are_dropped(api):
    REPLY.update(relation="duplicate", matched_ids=["zzz"])
    out = api.post("/dedup", json={"text": "Fullkrug talks with West Ham."}).json()
    assert out == {"is_duplicate": True, "matched_ids": ["a2"]}  # falls back to the closest article


def test_cutoff_publishes_without_llm(api, monkeypatch):
    monkeypatch.setenv("NEW_THRESHOLD", "0.5")
    assert api.post("/publish", json={"id": "x4", "text": "Museum opens Saturday."}).json() == \
        {"decision": "publish", "matched_ids": []}


def _rate_limit():
    """A RateLimitError like the one the OpenAI SDK raises."""
    import httpx
    from openai import RateLimitError
    return RateLimitError("rate limited", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None)


def test_fallback_chain_skips_limited_and_keyless_models(monkeypatch):
    from types import SimpleNamespace as NS
    import httpx
    from openai import APIStatusError
    from app import llm
    calls = []

    def parse(model, **_):
        """Fake API: the main model is rate-limited, the next one answers."""
        calls.append(model)
        if model == "main":
            raise _rate_limit()
        if model == "paid":  # a provider that asks for payment (402)
            raise APIStatusError("pay", response=httpx.Response(402, request=httpx.Request("POST", "http://x")), body=None)
        ans = Judgement(relation="new", matched_ids=[], update_line="", reason="")
        return NS(usage=NS(prompt_tokens=1, completion_tokens=1), choices=[NS(message=NS(parsed=ans))])

    monkeypatch.setattr(llm, "client", lambda *_: NS(chat=NS(completions=NS(parse=parse))))
    monkeypatch.setattr(llm, "_save", lambda: None)  # keep the shipped cache untouched
    monkeypatch.setattr(llm, "_paused", {})
    monkeypatch.setenv("LLM_MODEL", "main")
    monkeypatch.setenv("LLM_API_KEY", "k0")
    monkeypatch.setenv("LLM_FALLBACKS", "u1,,keyless; u3,k3,paid; u2,k2,small")  # the keyless entry is left out
    assert llm.ask("test system", "test user", Judgement).relation == "new"
    assert calls == ["main", "paid", "small"]  # limited and payment-only models skipped, the next one answered
    assert llm.ask("test system", "another user", Judgement).relation == "new"
    assert calls == ["main", "paid", "small", "small"]  # skipped models stay skipped while paused
    monkeypatch.setenv("LLM_FALLBACKS", "")  # only the paused main model is left
    with pytest.raises(APIStatusError):
        llm.ask("test system", "a third user", Judgement)  # out for 10 minutes: fails at once, no waiting
    assert calls == ["main", "paid", "small", "small"]  # nothing was called


def test_all_models_rate_limited_gives_503(api, monkeypatch):
    def limited(*_):
        """Fake LLM that is always rate-limited."""
        raise _rate_limit()

    monkeypatch.setattr(editor, "ask", limited)
    assert api.post("/dedup", json={"text": "Fullkrug talks with West Ham."}).status_code == 503


def test_no_shared_name_means_new_without_llm(api):
    # No candidate shares a rare name with this article, so it is new and the LLM is not asked.
    assert api.post("/publish", json={"id": "x5", "text": "Ajax appoint Sneijder as technical director."}).json() == \
        {"decision": "publish", "matched_ids": []}
