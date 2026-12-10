# Football news desk

A small FastAPI service for a football news app. It does three things:
- **`POST /dedup`** checks whether an incoming article repeats one we already published.
- **`POST /publish`** decides, like an editor, whether to publish an incoming article, use it to update a published one, or skip it.
- **`GET /squad`** is our own feature, the **Squad tracker**. For each club it shows who's out (injured, ill or suspended) and which squad moves are happening (transfers, loans, renewals and coach changes). It builds this from the published articles.

Everything runs on open-source models:
- `gpt-oss-120b` on Groq's free tier makes the judgements and reads squad facts.
- A local multilingual embedding model finds related articles.

The original brief is in [ASSIGNMENT.md](ASSIGNMENT.md). The report, [REPORT.docx](REPORT.docx), explains the approach, the decisions and their alternatives, the results and the limitations. [SHORT_REPORT.pdf](SHORT_REPORT.pdf) is a three-page summary.

## Quick start
You need Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

- The `.env` file holds the settings and the API key. If it's missing, copy `.env.example` to `.env` and set `GROQ_API_KEY`.
- On first use, the open-source embedding model (about 1 GB) downloads into `.models/`.
- Interactive docs are at http://localhost:8000/docs.

```bash
curl -X POST localhost:8000/dedup   -H 'Content-Type: application/json' -d '{"text": "..."}'
curl -X POST localhost:8000/publish -H 'Content-Type: application/json' -d '{"id": "in01", "text": "..."}'
curl -X PUT  localhost:8000/corpus  -H 'Content-Type: application/json' -d '{"articles": [{"id": "a1", "text": "..."}]}'
curl localhost:8000/corpus                        # current articles and their earlier versions
curl "localhost:8000/squad?club=Real%20Madrid"    # the Squad tracker, see below
```

At startup the service uses `data/news.csv` as the published corpus. `PUT /corpus` replaces it.

## Before you test: when the free model allowance is full
- **Your tests use our free allowance.** The `.env` file holds our free Groq key. Each model gets 200,000 tokens per day: `gpt-oss-120b` judges, and `gpt-oss-20b` is the fallback.
- **Our final tests on Thursday 10 December 2026 used up that day's `gpt-oss-120b` allowance.** Groq refills it steadily, at about 8,300 tokens per hour.
- **So please test from Friday 11 December 2026, 16:00 CET (Amsterdam time).** From then on, the full 200,000 tokens are available again.
- **Before then, the service still works.** But its answers come from the smaller fallback model, or it gives a `503` if that one is out too.
- **How far the allowance goes:** a decision costs about 1,150 tokens. A full day covers about 170 decisions on 120b, then about 170 more on 20b.
- **Using your own key:** put your own Groq key in `GROQ_API_KEY`.

## Settings (`.env`)
| Setting | Value | Meaning |
|---|---|---|
| `GROQ_API_KEY` | key | Groq's key. The free tier needs no card. Another provider's key can get its own line in the same way. |
| `LLM_API_KEY` | `${GROQ_API_KEY}` | Key for the provider at `LLM_BASE_URL`. It points to a provider's key line. |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible provider works. |
| `LLM_MODEL` | `openai/gpt-oss-120b` | The judging model. |
| `LLM_FALLBACKS` | Groq `gpt-oss-20b` | Tried in this order, with no waiting, when a model is rate-limited or failing. The format is `"base_url,api_key,model; ..."`. A busy model is skipped for as long as its provider says, or for 10 minutes. Entries without a key are skipped. Leave it empty to turn the fallbacks off. |
| `SQUAD_MODEL` | empty | The model that reads squad facts. Empty means `LLM_MODEL`. |
| `LLM_REASONING_EFFORT` | `low` | Sent only if set. |
| `APP_LANGUAGE` | `English` | Language of the "Update:" lines we write. |
| `EMBEDDING_MODEL` | `local:sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | `local:` runs an open-source model locally. Without the prefix, the provider's embedding API is used. |
| `CORPUS_PATH` | `data/news.csv` | Starting corpus. |
| `CACHE_PATH` | `cache/model_cache.json` | Saved model answers. Leave it empty to turn the file cache off. |
| `TOP_K` | `6` | How many similar articles are looked at. |
| `NEW_THRESHOLD` | `0.40` | Below this similarity, an article is new without asking the LLM. |

## How `/dedup` and `/publish` work
1. **Clean the text.** Remove citation marks like `[1]`, markdown and extra whitespace.
2. **Find the 6 most similar published articles** with a local open-source embedding model. It understands 50+ languages, so a Dutch, German, Italian or Turkish copy still finds the English original.
3. **Skip the LLM when the answer is obvious.** An exact copy is a duplicate. If nothing published is even moderately similar (below 0.40), the article is new.
4. **Keep only candidates that share a rare name.**
   - Names are the capitalised words of a text, with accents removed.
   - A name is rare if it appears in at most 5% of the published articles, or in at most 6 on a small corpus. That covers people and smaller clubs.
   - If no candidate shares a rare name with the incoming article, the article is new and the LLM isn't asked.
   - On the sample this cut the candidates from 6 to about 2 per article. That saves about 23% of the tokens and roughly halves the time. It likely cost one borderline case (in16, see the results).
5. **Otherwise, make one LLM call.**
   - The model reads the new article and the remaining candidates, and returns a fixed JSON answer.
   - It labels the relation as `duplicate`, `update` (the same story moved on), `conflict` (it contradicts a settled fact without saying it's a correction) or `new`.
   - It also returns the matched ids and, for updates, a one-line summary of what's new.
   - Article text is treated as untrusted data, so hidden instructions inside articles are ignored.
6. **Fixed code turns the label into the brief's answer:**

   | Relation | `POST /publish` | `POST /dedup` |
   |---|---|---|
   | duplicate | `skip`, with the articles that already cover it | `true`, same ids |
   | update | `update` the matched article (an "Update:" line goes on top, and the old version is kept) | `false`, `[]` |
   | conflict | `skip`, so the published fact stays | `false`, `[]` |
   | new | `publish` under the incoming id | `false`, `[]` |

`/publish` requests are handled one at a time in arrival order, so each article sees the earlier decisions.

Every model answer is cached by its exact input in `cache/model_cache.json`. The cache ships with the project. Inputs we already ran are answered instantly and cost nothing. Anything new is a live call.

## Our feature: the Squad tracker
**Why.** A fan wants to know who's missing this weekend and what's happening with transfers at their club. The news already says this, but it's spread over many articles. The tracker turns it into one page per club and one record per person.

**How to use it:**
```bash
curl localhost:8000/squad                         # every club, with how many players are out and how many moves
curl "localhost:8000/squad?club=Real%20Madrid"    # one club's page (nicknames like "Barça" or "Man Utd" work too)
curl "localhost:8000/squad?player=Yamal"          # one person's record, with the timeline of their move
```

A club page looks like this (shortened):
```json
{"club": "Real Madrid",
 "out": [{"player": "...", "status": "suspended", "reason": "suspension", "detail": "...",
          "expected_return": "...", "source": "n0.."}],
 "moves": {"incoming": [...], "outgoing": [...], "renewals": [...], "staff": [...]}}
```

What the fields mean:
- **Each move:** a type (`transfer`, `loan`, `renewal`, `pre_contract` or `coach`), a stage (`rumour`, `talks`, `agreed`, `medical`, `done` or `collapsed`), the clubs, the fee, and the article it came from.
- **A person's record:** it also has a timeline of the move's stages.
- **Not found:** an unknown club or player gives `404`.

**How it works:**
- **A page reads only the articles it needs.**
  - A club page reads the articles that mention the club, by its name, a nickname or a word of its name (like "United"). Then it reads the articles that name players already known at the club.
  - A player page reads the articles with the player's surname.
  - The overview never reads. It shows what has been read so far and how many articles are still unread.
- **Batching.** One LLM call reads up to 15 articles, and a request reads at most 30 new articles. Facts are stored with the article text they came from, so an article is read again only if it changes, for example after an update.
- **One record per person, and the latest report wins.** Facts are merged in arrival order. "Back" (fit again) takes a player off the out list. A completed move changes the person's club.
- **Only what the articles say.** The prompt forbids outside knowledge, because this dataset's football world is partly fictional. Here, Konaté plays for Real Madrid.
- **Cost.** A new club page takes about 2 LLM calls and about 5,000 tokens. Reading every article would take about 10 calls and 40,000 tokens. Pages already read cost nothing.

**Checks on the sample** (`python -m eval.run_eval squad`):
- **The text search missed no one,** compared with reading every article.
- **Hand checks passed:**
  - Real Madrid shows Konaté and Bellingham suspended, Courtois and Endrick out, and Valverde renewed.
  - Barcelona shows Yamal out with a grade-one tear, and Pedri doubtful.
  - Brown's move from Fenerbahçe to Liverpool is agreed, and Heaven's move collapsed.

## Results on the sample data
To reproduce the results, after the time in "Before you test" above:
```bash
LLM_FALLBACKS= python -m eval.run_eval replay dedup extra removal squad
```
- Setting `LLM_FALLBACKS=` turns the fallbacks off, so every number comes from 120b.
- The run makes about 80 LLM calls, roughly 90,000 tokens. That's about half of a day's 120b allowance. Answers already in the cache are free.
- It takes about 10 minutes, mostly because of Groq's free limit of 8,000 tokens per minute.
- The step `squad_reference` also reads every article to compare against reading page by page. It costs about 40,000 more tokens, so it isn't part of the command above.

To run the offline tests (12 tests, with a fake model): `python -m pytest`.

| Check | Result |
|---|---|
| `/publish` replay of the 30 incoming articles in order, against our hand-made answer key (`eval/gold.json`) | **28/30** with the name filter, which is the shipped setup. 30/30 without it. A final rerun on 10 December got in01–in10 all right, then stopped when the day's allowance ran out. Both misses are borderline. in12, a revised injury timeline judged a conflict, has flipped between runs before, also without the filter. in16, a fee of about £16m against about £15m judged an update, was right in every run without the filter and wrong in both runs with it. So in16 is most likely the filter's cost. |
| `/dedup` on each incoming article alone | 30/30, measured without the name filter |
| 14 extra hand-written cases from other articles: paraphrases, Spanish, French and Turkish copies, updates, conflicts, a different player, a roundup and a hidden instruction | **14/14** with the name filter |
| Removal test: delete the matching article, and the answer must change to "new" | 6/6 |
| Outcome check: did the corpus change exactly as each decision says? | No anomalies |
| Squad tracker: page-by-page reading compared with reading everything, plus the hand checks | No one missed. All hand checks passed. |

**Efficiency and speed:**
- **LLM calls:** at most one per incoming article. The shortcuts skip it for exact copies, unrelated articles, and articles that share no rare name with a candidate.
  - A first design, which extracted every claim and rewrote articles, would have needed about 170 calls for the sample. We need about 30.
  - Answers already in the shipped cache make **0** calls. A fully cached replay of the 30 articles takes 0.3 seconds.
- **Tokens:** about 1,150 per decision with the name filter, and about 1,500 without it.
- **Time:** the model answers in under a second. Groq's free tier allows 8,000 tokens per minute per model.
  - The 30-article replay took about 3.5 seconds per article on 120b alone, while it still waited on that limit.
  - Now a busy 120b hands over to 20b at once, so nothing waits on the per-minute limit.
- **Daily capacity:** about 170 decisions on 120b, then about 170 more on 20b. Each model gets 200,000 tokens per day.

## Key decisions
All decisions, with the alternatives and why we didn't choose them, are in [REPORT.docx](REPORT.docx). The main ones:
- **One label per article, not one label per claim.** Less code and fewer tokens. Per-claim labels remain an option for smaller models.
- **An "Update:" line instead of an LLM rewrite.** No extra call, and no invented facts.
- **Conflicting reports are skipped.** The published fact stays, because "newest wins" would have overwritten a correct fact (in17).
- **Plain code before the LLM.** The similarity cut-off and the rare-name filter decide the easy cases. The LLM only sees the few candidates that matter.
- **Squad pages read only what they need,** instead of reading the whole corpus up front: about 2 calls per club instead of about 10.
- **Free, open-source models only.** We use Groq's free tier, with a fallback chain that never waits. We rejected paid tiers and providers that asked for payment: Mistral, Cerebras and SambaNova.
- **We check outcomes, not just labels.** That's how we caught the model writing a German update line into an English article. `APP_LANGUAGE` fixed it.

## Assumptions and limitations
- **Truth and time:** the published articles are the truth. The model's outside knowledge isn't used, because the data's football world is partly fictional. The data has no dates, so arrival order stands in for time.
- **Duplicates:** a duplicate brings no important new information. Different wording, extra statistics or rounded numbers don't count as new.
- **Prompt examples:** two examples in the prompt are close to sample cases: "longer than first expected" (in12) and "about 15 million" vs "about 16 million" (in16). They illustrate general rules, but the sample scores may be slightly optimistic because of them. The 14 extra cases don't depend on them.
- **Updates:** an update keeps the article's id and saves the previous version. New articles stay in their original language.
- **Embedding window:** the embedding model reads roughly the first 128 tokens of each article. News puts the key facts first, but very long articles are only partly compared.
- **Name filter:** an article must share a rare name with a published one to be compared.
  - An article that names nobody, or that names a player only by a nickname, is treated as new.
  - Names written in another alphabet don't match their Latin spelling.
- **Free tier limits:** each model gets 8,000 tokens per minute and 200,000 per day.
  - When 120b is busy or used up, 20b answers at once. A busy model is skipped until its provider says it's free again.
  - Answers from 20b can differ slightly from 120b's.
  - If every model is out, the API answers `503` at once. It only waits when a model frees up within a minute.
- **Squad tracker:**
  - The latest report wins, so a vague later mention can replace a more detailed earlier injury reason.
  - Clubs are found by text, so a club named only by an unusual nickname can be missed.
  - A request reads at most 30 new articles. The next request reads the rest, and the overview shows how many are unread.
  - The overview only counts what the pages have read so far.
- **Single process:** state lives in memory, in one process. A restart reloads `CORPUS_PATH`.

## Next steps (Phase 2)
- **Smaller models.** On Groq's free tier, `gpt-oss-20b` wasn't faster than 120b, because the per-minute token limit dominates. It also made one more real mistake: a collapsed sale judged a conflict. A smaller model pays off on a paid tier or self-hosted. Splitting the one-label judgement into per-claim checks would help it.
- **Throughput.** A paid tier or a self-hosted model, for example vLLM on a GPU, removes the per-minute limit. Several articles could also be judged in one call.
- **A bigger corpus.**
  - Replace the numpy scan with a vector index such as FAISS or pgvector.
  - Replace the in-memory state with a database, so several workers can share it.
  - A per-article lock would let unrelated articles run in parallel.
- **Dates.** With publication dates, time order would no longer depend on arrival order.
- **Squad tracker.**
  - Read each new article in the background when it's published, so a page never waits on the LLM.
  - Keep a nickname list per club.

## Project files
- `app/main.py`: the endpoints and in-memory state.
- `app/editor.py`: candidate search, the shortcuts and name filter, the prompt and the decision mapping.
- `app/squad.py`: the Squad tracker, covering the targeted reading, the fact extraction and the per-person records.
- `app/llm.py`: model calls (Groq or any OpenAI-compatible provider, plus local embeddings), with the fallback chain, the cache and usage counters.
- `cache/model_cache.json`: the shipped model answers, which make the sample run reproducible.
- `eval/`: the answer key, the extra cases and the evaluation script.
- `tests/`: offline tests.
- `REPORT.docx`: the project report.
- `SHORT_REPORT.pdf`: a three-page summary of the project.
