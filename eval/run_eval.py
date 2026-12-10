"""Evaluation. Step 1: retrieval check and cut-off calibration (run: python -m eval.run_eval retrieval)."""
import json
import sys

import numpy as np

from app.main import get_desk  # first: it loads .env
from app.editor import clean, embed, unit

GOLD = json.load(open("eval/gold.json"))
INCOMING = json.load(open("data/incoming_news.json"))["items"]


def retrieval(top_k=6):
    """Is each expected article among the top_k candidates? Also suggests the 'nothing similar' cut-off."""
    desk = get_desk()
    gold_sims, new_best = [], []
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
            ok = all(r <= top_k for r in ranks.values())
            print(f"{item['id']} {g['decision']:7} {'OK  ' if ok else 'MISS'} ranks {ranks}  {best}")
        else:
            new_best.append(float(sims.max()))
            print(f"{item['id']} {g['decision']:7} (new)  {best}")
    floor = min(gold_sims)
    print(f"\nlowest similarity of an expected article: {floor:.3f}")
    print(f"best similarity of each 'publish' item: {sorted(round(x, 3) for x in new_best)}")
    print(f"a cut-off of {floor - 0.05:.3f} (5-point margin) would skip the LLM for "
          f"{sum(x < floor - 0.05 for x in new_best)} of {len(new_best)} publish items")


if __name__ == "__main__":
    {"retrieval": retrieval}[sys.argv[1] if len(sys.argv) > 1 else "retrieval"]()
