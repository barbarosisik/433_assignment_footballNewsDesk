"""OpenAI calls (chat + embeddings) behind one JSON cache, with usage counters."""
import hashlib
import json
import os
import pathlib
import time

from openai import APIConnectionError, APIStatusError, BadRequestError, OpenAI

SKIPPABLE = (APIConnectionError, APIStatusError)  # rate limit, payment, auth, server error or timeout: next model

STATS = {"llm_calls": 0, "llm_cached": 0, "fallback_calls": 0, "embed_calls": 0, "embed_cached": 0,
         "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0}  # read by the eval report
_clients = {}  # one client per provider (base URL, key)
_paused = {}  # (base URL, model) -> time until which it is skipped after a failure
_last_error = None  # the most recent provider error, re-raised when every model is busy
_local = {}  # loaded local embedding models
_cache_file = pathlib.Path(os.getenv("CACHE_PATH", "cache/model_cache.json"))
_cache = json.loads(_cache_file.read_text()) if _cache_file.is_file() else {}


def _key(*parts):
    """Cache key: a hash of the exact input, including the model name."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _save():
    """Write the cache to disk (skipped when CACHE_PATH is empty)."""
    if os.getenv("CACHE_PATH", "x"):
        _cache_file.parent.mkdir(parents=True, exist_ok=True)
        _cache_file.write_text(json.dumps(_cache, ensure_ascii=False))


def client(url=None, key=None):
    """One client per provider (base URL and key); defaults to the main provider (LLM_BASE_URL, LLM_API_KEY)."""
    url = url or os.getenv("LLM_BASE_URL") or None
    key = key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if (url, key) not in _clients:
        _clients[(url, key)] = OpenAI(api_key=key, base_url=url,
                                      max_retries=0, timeout=60)  # never wait on one model: skip it
    return _clients[(url, key)]


def chain(model=None):
    """The models to try, in order: the main one (LLM_MODEL, or `model`), then LLM_FALLBACKS
    ("base_url,api_key,model; ..."). Entries without a key are left out."""
    main = (os.getenv("LLM_BASE_URL") or None, os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            model or os.getenv("LLM_MODEL"))
    rest = [tuple(x.strip() for x in f.split(",")) for f in os.getenv("LLM_FALLBACKS", "").split(";") if f.count(",") == 2]
    return [m for m in [main] + rest if m[1]]


def embed(texts):
    """Return one embedding per text; cache misses are embedded in batches."""
    model = os.getenv("EMBEDDING_MODEL", "local:sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    keys = [_key("emb", model, t) for t in texts]
    todo = list({k: t for k, t in zip(keys, texts) if k not in _cache}.items())  # unique misses
    STATS["embed_cached"] += len(texts) - len(todo)
    # Embed misses in chunks of 500 texts per call.
    for i in range(0, len(todo), 500):
        chunk = todo[i:i + 500]
        vectors = _vectors(model, [t for _, t in chunk])
        STATS["embed_calls"] += 1
        # Store each vector, rounded to keep the shipped cache small.
        for (k, _), v in zip(chunk, vectors):
            _cache[k] = [round(float(x), 6) for x in v]
    if todo:
        _save()
    return [_cache[k] for k in keys]


def _vectors(model, texts):
    """Embed with a local open-source model ("local:<name>", via fastembed) or an OpenAI-compatible API."""
    if model.startswith("local:"):
        from fastembed import TextEmbedding  # only needed for local models
        if model not in _local:  # load each local model once (downloads into .models/ the first time)
            _local[model] = TextEmbedding(model.removeprefix("local:"), cache_dir=".models")
        return list(_local[model].embed(texts))
    return [d.embedding for d in client().embeddings.create(model=model, input=texts).data]


def ask(system, user, schema, model=None, max_tokens=None):
    """One structured LLM call that returns a `schema` object; cached by its exact input.
    `model` overrides LLM_MODEL; `max_tokens` caps the answer. Models are tried in chain order with no
    waiting: a busy model is skipped until its provider says it is free again, and the next one answers."""
    effort = os.getenv("LLM_REASONING_EFFORT") or None
    options = chain(model)
    keys = [_key("llm", name, effort, system, user, schema.model_json_schema()) for _, _, name in options]
    # A cached answer from any model in the chain is used first (the main model's if it has one).
    for k in keys:
        if k in _cache:
            STATS["llm_cached"] += 1
            return schema.model_validate(_cache[k])
    extra = {"reasoning_effort": effort} if effort else {}  # only sent when set
    if max_tokens:
        extra["max_completion_tokens"] = max_tokens
    global _last_error
    # Round 1 skips busy models without waiting; later rounds only run if every model was busy for seconds.
    for attempt in range(4):
        for n, (url, key, name) in enumerate(options):  # chain order
            if time.time() < _paused.get((url, name), 0):
                continue  # busy: go straight to the next model
            start = time.time()
            try:
                resp = client(url, key).chat.completions.parse(model=name, response_format=schema, **extra,
                                                               messages=[{"role": "system", "content": system},
                                                                         {"role": "user", "content": user}])
            except SKIPPABLE as e:  # rate-limited or failing: skip it until the provider says it is free again
                if isinstance(e, BadRequestError):
                    raise  # the request itself was rejected; the squad reader splits its batch and retries
                retry = getattr(getattr(e, "response", None), "headers", {}).get("retry-after", "")
                _paused[(url, name)] = time.time() + (float(retry) if retry.replace(".", "", 1).isdigit() else 600)
                _last_error = e
                continue
            STATS["llm_seconds"] += time.time() - start
            STATS["llm_calls"] += 1
            STATS["fallback_calls"] += n > 0
            STATS["tokens_in"] += resp.usage.prompt_tokens
            STATS["tokens_out"] += resp.usage.completion_tokens
            answer = resp.choices[0].message.parsed
            _cache[keys[n]] = answer.model_dump()
            _save()
            return answer
        soonest = min(_paused.get((u, m), 0) for u, _, m in options) - time.time()
        if soonest > 60:
            break  # every model is out for longer than a minute: fail at once instead of waiting
        time.sleep(max(soonest, 0))  # every model busy for seconds only (rare): wait for the first one
    raise _last_error  # still nothing free; a rate limit becomes a 503 in the API
