# Football news desk

A small FastAPI service for a football news app. It checks whether an incoming article repeats one we already published (`/dedup`). It also decides, like an editor, whether to publish an incoming article, use it to update a published one, or skip it (`/publish`). Everything runs on open-source models: `gpt-oss-120b` on Groq for the editorial judgement, and a local multilingual embedding model to find related articles. The original brief is in [ASSIGNMENT.md](ASSIGNMENT.md).

*The Squad tracker feature is added in the next build step.*

## Quick start
You need Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

- The `.env` file holds the settings and the API keys. If it's missing, copy `.env.example` to `.env` and set `GROQ_API_KEY`.
- On first use, the open-source embedding model (about 1 GB) downloads into `.models/`.
- Interactive docs are at http://localhost:8000/docs.

```bash
curl -X POST localhost:8000/dedup   -H 'Content-Type: application/json' -d '{"text": "..."}'
curl -X POST localhost:8000/publish -H 'Content-Type: application/json' -d '{"id": "in01", "text": "..."}'
curl -X PUT  localhost:8000/corpus  -H 'Content-Type: application/json' -d '{"articles": [{"id": "a1", "text": "..."}]}'
curl localhost:8000/corpus   # current articles and their earlier versions
```

At startup the service uses `data/news.csv` as the published corpus. `PUT /corpus` replaces it.

## Settings (`.env`)
| Setting | Value | Meaning |
|---|---|---|
| `GROQ_API_KEY` | key | Groq's key (free tier, no card). Another provider's key can get its own line in the same way. |
| `LLM_API_KEY` | `${GROQ_API_KEY}` | Key for the provider at `LLM_BASE_URL`. It points to a provider's key line. |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible provider works. |
| `LLM_MODEL` | `openai/gpt-oss-120b` | The judging model. |
| `LLM_FALLBACKS` | Groq `gpt-oss-20b` | Tried in this order, with no waiting, when a model is rate-limited or failing, as `"base_url,api_key,model; ..."`. A busy model is skipped for as long as its provider says, or 10 minutes. Entries without a key are skipped. Leave empty to turn the fallbacks off. |
| `LLM_REASONING_EFFORT` | `low` | Sent only if set. |
| `APP_LANGUAGE` | `English` | Language of the "Update:" lines we write. |
| `EMBEDDING_MODEL` | `local:sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | `local:` runs an open-source model locally. Without the prefix, the provider's embedding API is used. |
| `CORPUS_PATH` | `data/news.csv` | Starting corpus. |
| `CACHE_PATH` | `cache/model_cache.json` | Saved model answers. Leave empty to turn the file cache off. |
| `TOP_K` | `6` | How many similar articles the LLM compares against. |
| `NEW_THRESHOLD` | `0.40` | Below this similarity, an article is new without asking the LLM. |

## How it works
1. **Clean** the text: remove citation marks like `[1]`, markdown and extra whitespace.
2. **Find the 6 most similar published articles** with a local open-source embedding model. It understands 50+ languages, so a Dutch, German, Italian or Turkish copy still finds the English original.
3. **Skip the LLM when the answer is obvious.** An exact copy is a duplicate. If nothing published is even moderately similar (below 0.40), the article is new.
4. **Otherwise, make one LLM call.** The model reads the new article and the 6 candidates and returns a fixed JSON answer. It labels the relation as `duplicate`, `update` (the same story moved on), `conflict` (contradicts a settled fact without saying it's a correction) or `new`. It also returns the matched ids and, for updates, a one-line summary of what's new. Article text is treated as untrusted data, and hidden instructions inside articles are ignored.
5. **Fixed code turns the label into the brief's answer:**

   | Relation | `POST /publish` | `POST /dedup` |
   |---|---|---|
   | duplicate | `skip`, with the articles that already cover it | `true`, same ids |
   | update | `update` the matched article (an "Update:" line goes on top, and the old version is kept) | `false`, `[]` |
   | conflict | `skip`, so the published fact stays | `false`, `[]` |
   | new | `publish` under the incoming id | `false`, `[]` |

`/publish` requests are handled one at a time in arrival order, so each article sees the earlier decisions. Every model answer is cached by its exact input in `cache/model_cache.json`. The cache ships with the project, so the sample run reproduces our results instantly.

## Results on the sample data
Run them with `python -m eval.run_eval replay dedup extra removal`. The offline tests run with `python -m pytest`, using a fake model.

| Check | Result |
|---|---|
| `/publish` replay of the 30 incoming articles in order, against our hand-made answer key (`eval/gold.json`) | **30/30** decisions and matched ids |
| `/dedup` on each incoming article alone | 30/30 (run before the final prompt tweak; the final prompt has re-checked 19/19 so far) |
| 14 extra hand-written cases from other articles: paraphrase, Spanish, French and Turkish copies, updates, conflicts, a different player, a roundup, a hidden instruction | 13/14 before the final prompt tweak; the one miss (a hidden instruction) now passes 5/5 |
| Removal test: delete the matching article, and the answer must change to "new" | 6/6 |
| Outcome check: did the corpus change exactly as each decision says? | No anomalies |

**Efficiency and speed:**
- **LLM calls:** 29 for the 30 articles. One article skipped the LLM through the similarity cut-off. A first design (per-article extraction plus rewrites) would have needed about 170. Replaying from the shipped cache makes **0** calls and takes 0.3 seconds.
- **Tokens:** about 1,500 per decision.
- **Time:** the model answers in about 0.7 seconds. Groq's free tier allows 8,000 tokens per minute, so a long run averages about 8 seconds per article.

## Key decisions
All decisions, with the alternatives and why we didn't choose them, are in [DECISIONS.md](DECISIONS.md). The main ones:
- **One label per article, not one label per claim.** Less code and fewer tokens. Per-claim labels remain an option for smaller models.
- **An "Update:" line instead of an LLM rewrite.** No extra call, and no invented facts.
- **Conflicting reports are skipped.** The published fact stays, because "newest wins" would have overwritten a correct fact (in17).
- **A fully open-source stack** that is fast and costs nothing on Groq's free tier.
- **We check outcomes, not just labels.** That's how we caught the model writing a German update line into an English article (fixed with `APP_LANGUAGE`).

## Assumptions and limitations
- **Truth and time:** the published articles are the truth, and the model's outside knowledge isn't used, because the data's football world is partly fictional. The data has no dates, so arrival order stands in for time.
- **Duplicates:** a duplicate brings no important new information. Different wording, extra statistics or rounded numbers don't count as new.
- **Updates:** an update keeps the article's id and saves the previous version. New articles stay in their original language.
- **Embedding window:** the embedding model reads roughly the first 128 tokens of each article. News puts the key facts first, but very long articles are only partly compared.
- **Groq free tier limits:** 8,000 tokens per minute and 200,000 tokens per day for `gpt-oss-120b`.
  - Short limits are handled by waiting.
  - When Groq's 120b is busy, the next model in the chain answers at once, with no waiting: Groq's 20b. More free providers can be added to the chain in `.env`. A busy model is skipped until its provider says it is free again. The service only waits if every model is busy for a few seconds, and it gives a 503 if every model is out for longer than a minute.
  - If both models are limited, the API returns `503` with a clear message.
- **Single process:** state lives in memory, in one process. A restart reloads `CORPUS_PATH`.

## Project files
- `app/main.py`: the endpoints and in-memory state.
- `app/editor.py`: candidate search, shortcuts, the prompt and the decision mapping.
- `app/llm.py`: model calls (Groq or any OpenAI-compatible provider, plus local embeddings), with the cache and usage counters.
- `eval/`: the answer key, extra cases and the evaluation script.
- `tests/`: offline tests.
- `DECISIONS.md`: decisions and their alternatives.
- `PLAN.md`: the build plan.
- `LOG.md`: the work log.
