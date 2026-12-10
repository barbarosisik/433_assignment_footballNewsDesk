"""OpenAI calls (chat + embeddings) behind one JSON cache, with usage counters."""
import hashlib
import json
import os
import pathlib
import time

from openai import OpenAI, RateLimitError

STATS = {"llm_calls": 0, "llm_cached": 0, "fallback_calls": 0, "embed_calls": 0, "embed_cached": 0,
         "tokens_in": 0, "tokens_out": 0, "llm_seconds": 0.0}  # read by the eval report
_client = None
_paused_until = 0.0  # while in the future, the main model is skipped (it was rate-limited)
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


def client():
    """One shared client for any OpenAI-compatible provider (LLM_BASE_URL + LLM_API_KEY)."""
    global _client
    if _client is None:
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")  # provider key, else OpenAI's
        _client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None,
                         max_retries=8)  # free tiers rate-limit bursts; the SDK waits and retries
    return _client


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


def ask(system, user, schema):
    """One structured LLM call that returns a `schema` object; cached by its exact input.
    If the main model stays rate-limited, LLM_FALLBACK_MODEL answers for the next 10 minutes."""
    global _paused_until
    fallback = os.getenv("LLM_FALLBACK_MODEL") or None
    model = fallback if fallback and time.time() < _paused_until else os.getenv("LLM_MODEL")
    effort = os.getenv("LLM_REASONING_EFFORT") or None
    k = _key("llm", model, effort, system, user, schema.model_json_schema())
    if k in _cache:
        STATS["llm_cached"] += 1
        return schema.model_validate(_cache[k])
    extra = {"reasoning_effort": effort} if effort else {}  # only sent when set
    start = time.time()
    try:
        resp = client().chat.completions.parse(model=model, response_format=schema, **extra,
                                               messages=[{"role": "system", "content": system},
                                                         {"role": "user", "content": user}])
    except RateLimitError:  # still limited after the SDK's own waits and retries
        if not fallback or model == fallback:
            raise  # nothing left to try; the API turns this into a 503
        _paused_until = time.time() + 600  # skip the main model for 10 minutes
        return ask(system, user, schema)  # answer with the fallback model
    STATS["llm_seconds"] += time.time() - start
    STATS["llm_calls"] += 1
    STATS["fallback_calls"] += model == fallback
    STATS["tokens_in"] += resp.usage.prompt_tokens
    STATS["tokens_out"] += resp.usage.completion_tokens
    answer = resp.choices[0].message.parsed
    _cache[k] = answer.model_dump()
    _save()
    return answer
