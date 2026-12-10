"""Evaluation. Run: python -m eval.run_eval [retrieval|replay|dedup|extra|removal|all]"""
import csv
import json
import sys
import time

import numpy as np
from fastapi.testclient import TestClient

import app.main as main  # first: it loads .env
from app import llm
from app.editor import clean, embed, unit

GOLD = json.load(open("eval/gold.json"))
EXTRA = json.load(open("eval/extra_cases.json"))["cases"]
INCOMING = json.load(open("data/incoming_news.json"))["items"]
CORPUS = [{"id": a["id"], "text": a["text"]} for a in csv.DictReader(open("data/news.csv", newline="", encoding="utf-8"))]
api = TestClient(main.app)


def fresh(articles=CORPUS):
    """Reset the service to a corpus (the original one by default)."""
    api.put("/corpus", json={"articles": articles})


def corpus():
    """Current corpus as {id: text}."""
    return {a["id"]: a["text"] for a in api.get("/corpus").json()["articles"]}


def usage(before, start):
    """Print model usage and time since a STATS snapshot."""
    d = {k: llm.STATS[k] - before[k] for k in before}
    print(f"  usage: {d['llm_calls']} live LLM calls ({d['fallback_calls']} by the fallback model), {d['llm_cached']} cached, {d['embed_calls']} embedding batches, "
          f"{d['tokens_in']} tokens in / {d['tokens_out']} out, LLM {d['llm_seconds']:.1f}s, wall {time.time() - start:.1f}s")


def retrieval(top_k=6):
    """Step 1 check: is each expected article among the top_k candidates? Suggests the cut-off."""
    fresh()
    desk, gold_sims, new_best = main.desk, [], []
    # One line per incoming item: expected articles, their rank and similarity, and the best match.
    for item in INCOMING:
        sims = desk.vecs @ unit(embed([clean(item["text"])]))[0]
        order = [desk.ids[j] for j in np.argsort(-sims)]
        g = GOLD[item["id"]]
        expected = [i for i in g["matched"] if i in desk.ids]  # in18-style ids don't exist yet
        best = f"best {order[0]} {sims.max():.3f}"
        if expected:
            ranks = {i: order.index(i) + 1 for i in expected}
            gold_sims += [float(sims[desk.ids.index(i)]) for i in expected]
            print(f"{item['id']} {g['decision']:7} {'OK  ' if max(ranks.values()) <= top_k else 'MISS'} ranks {ranks}  {best}")
        else:
            new_best.append(float(sims.max()))
            print(f"{item['id']} {g['decision']:7} (new)  {best}")
    floor = min(gold_sims)
    print(f"\nlowest similarity of an expected article: {floor:.3f}")
    print(f"best similarity of each 'publish' item: {sorted(round(x, 3) for x in new_best)}")


def replay():
    """Task 2: publish the 30 items in order; check each decision and what changed in the corpus."""
    fresh()
    stats, start, right, ids_right, confusion = dict(llm.STATS), time.time(), 0, 0, {}
    # One line per item: the answer, the expected answer, and the outcome check of the corpus change.
    for item in INCOMING:
        before = corpus()
        t = time.time()
        ans = api.post("/publish", json={"id": item["id"], "text": item["text"]}).json()
        secs, after, g = time.time() - t, corpus(), GOLD[item["id"]]
        changed = [i for i in before if after[i] != before[i]]
        added = [i for i in after if i not in before]
        options = [g] + g.get("alt", [])
        dec_ok = any(ans["decision"] == o["decision"] for o in options)
        ids_ok = any(ans["decision"] == o["decision"] and set(ans["matched_ids"]) == set(o["matched"]) for o in options)
        right, ids_right = right + dec_ok, ids_right + ids_ok
        key = (g["decision"], ans["decision"])
        confusion[key] = confusion.get(key, 0) + 1
        # Outcome check: the corpus must change exactly as the decision says.
        expected_change = {"skip": ([], []), "publish": ([], [item["id"]]), "update": (ans["matched_ids"], [])}[ans["decision"]]
        anomaly = "" if (changed, added) == expected_change else f"  ANOMALY changed={changed} added={added}"
        print(f"{item['id']} {'OK ' if ids_ok else ('DEC' if dec_ok else 'BAD')} got {ans['decision']} {ans['matched_ids']}"
              f" | expected {g['decision']} {g['matched']} | {secs:.1f}s | {main.desk.last['reason']}{anomaly}")
        for i in changed:  # show the new "Update:" line
            print(f"      {i}: {after[i].split(chr(10))[0]}")
    print(f"\nreplay: decisions right {right}/{len(INCOMING)}, decisions and ids right {ids_right}/{len(INCOMING)}")
    print("confusion (expected -> got):", {f"{e}->{g}": n for (e, g), n in sorted(confusion.items())})
    usage(stats, start)


def dedup():
    """Task 1: each item alone against the original corpus."""
    fresh()
    stats, start, right = dict(llm.STATS), time.time(), 0
    # One line per item: is_duplicate and ids versus the answer key.
    for item in INCOMING:
        ans = api.post("/dedup", json={"text": item["text"]}).json()
        g = GOLD[item["id"]]
        ok = ans["is_duplicate"] == g["dedup"] and (not g["dedup"] or set(ans["matched_ids"]) == set(g["matched"]))
        right += ok
        print(f"{item['id']} {'OK ' if ok else 'BAD'} {ans} | expected {g['dedup']} {g['matched'] if g['dedup'] else []}")
    print(f"\ndedup: right {right}/{len(INCOMING)}")
    usage(stats, start)


def extra():
    """Held-out hand-written cases, each judged alone against the original corpus."""
    fresh()
    stats, start, right = dict(llm.STATS), time.time(), 0
    # One line per case: the judged relation and ids versus the expected ones.
    for case in EXTRA:
        relation, matched, line = main.desk.analyse(case["text"])
        ok = relation == case["relation"] and any(set(matched) == set(m) for m in [case["matched"]] + case.get("alt", []))
        right += ok
        print(f"{case['id']} {'OK ' if ok else 'BAD'} {relation} {matched} | expected {case['relation']} {case['matched']}"
              f" | {case['kind']}" + (f"\n      update line: {line}" if line else ""))
    print(f"\nextra cases: right {right}/{len(EXTRA)}")
    usage(stats, start)


def removal():
    """Delete the matching article(s); the same item must then be judged new."""
    stats, start, right, items = dict(llm.STATS), time.time(), 0, {i["id"]: i["text"] for i in INCOMING}
    # One line per item: its relation once its matching articles are gone.
    for iid in ["in02", "in04", "in11", "in14", "in27", "in28"]:
        drop = set(GOLD[iid]["matched"])
        fresh([a for a in CORPUS if a["id"] not in drop])
        relation, matched, _ = main.desk.analyse(items[iid])
        right += relation == "new"
        print(f"{iid} without {sorted(drop)}: {'OK ' if relation == 'new' else 'BAD'} {relation} {matched}")
    print(f"\nremoval: right {right}/6")
    usage(stats, start)


def squad():
    """Feature check: publish the 30 items in order, then show the squad pages the plan checks."""
    fresh()
    for item in INCOMING:  # quiet replay (cached after the first run)
        api.post("/publish", json={"id": item["id"], "text": item["text"]})
    stats, start = dict(llm.STATS), time.time()
    overview = api.get("/squad").json()
    while overview["articles_not_read_yet"]:  # each request reads at most MAX_READ new articles
        overview = api.get("/squad").json()
    print("clubs:", [(c["club"], c["out"], c["moves"]) for c in overview["clubs"][:15]])
    print("unassigned:", overview["unassigned"])
    # One block per club page: who's out, then the moves.
    for club in ["Real Madrid", "Barcelona", "Liverpool", "Manchester United"]:
        page = api.get("/squad", params={"club": club}).json()
        print(f"\n== {page['club']}\nout:", [(o["player"], o["status"], o["reason"], o["expected_return"], o["source"]) for o in page["out"]])
        for kind, moves in page["moves"].items():  # incoming, outgoing, renewals, staff
            print(f"{kind}:", [(m["person"], m["move"]["type"], m["move"]["stage"], m["move"]["from"], m["move"]["to"]) for m in moves])
    # One line per person the plan checks.
    for person in ["Archie Brown", "Ayden Heaven", "Federico Valverde", "Kilian Belazzoug", "Lamine Yamal", "Ibrahim Maza"]:
        r = api.get("/squad", params={"player": person})
        print(f"\n{person}:", r.json() if r.status_code == 200 else r.status_code)
    usage(stats, start)


if __name__ == "__main__":
    steps = {"retrieval": retrieval, "replay": replay, "dedup": dedup, "extra": extra, "removal": removal, "squad": squad}
    # Run one named step, or all of them in order.
    for name in steps if sys.argv[1:] == ["all"] else sys.argv[1:] or ["retrieval"]:
        print(f"\n===== {name} =====")
        steps[name]()
