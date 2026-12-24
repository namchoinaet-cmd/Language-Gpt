# Language-Gpt

## Diacritic Restorer 1.0

A pure-Python Vietnamese diacritic restoration component. It uses a
configurable accent map, unigram/bigram counts, and log-scored beam search;
it requires no third-party packages or GPU.

Run the interactive restorer:

```sh
python3 restorer.py
```

Use it from Python:

```python
from restorer import DiacriticRestorer

restorer = DiacriticRestorer()
result = restorer.restore("toi yeu viet nam")
print(result["text"])  # tôi yêu Việt Nam
```

`restore()` returns the restored text, `PASS`/`WARNING` status, unknown and
ambiguous words, and the winning log-score. The bundled dictionaries are
small examples, not a complete Vietnamese lexicon. Extend
`accent_map.json`, `unigram.json`, and `bigram.json` with UTF-8 JSON objects
to improve coverage and ranking. Bigram keys use `previous|current`, with
`<s>` denoting the start of a sentence.

Run the built-in test suite with:

```sh
python3 -m unittest -v
```

## Language-GPT API

The API exposes `GET /health` and authenticated `POST /v1/process`. Set a
long, random API key in `LANGUAGE_GPT_API_KEY`, then install dependencies
and start it on localhost:

```sh
export LANGUAGE_GPT_API_KEY='replace-with-a-long-random-secret'
python3 -m pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

Example request:

```sh
curl -X POST http://127.0.0.1:8000/v1/process \
  -H "Authorization: Bearer $LANGUAGE_GPT_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"text":"toi yeu viet nam"}'
```

The response contains the restored `output`, status and diagnostics, plus a
`session_id` and turn number. Send the returned `session_id` with later
requests to retain context across turns; omitting it starts a new session.
Memory is isolated per session, held only in the API process, and bounded to
the latest eight turns and 1,000 active sessions. It is lost on restart and
is not shared between multiple server workers. `/v1/process` requires the
configured bearer API key. Keep the key secret and use HTTPS for any public
deployment.

### Connect a custom GPT

ChatGPT cannot call a service running only on your computer. Deploy the API
to a host that provides a public HTTPS URL and set `LANGUAGE_GPT_API_KEY` in
the host's secret environment settings. Replace
`https://YOUR_PUBLIC_API_HOST` in `openapi.yaml` with that URL. In the GPT
editor, add an Action, configure authentication as **API Key → Bearer** with
the same key, and paste in the updated `openapi.yaml` contents. The Action
can then call `/v1/process` and reuse the returned `session_id`. Never put
the secret key in this repository or in the OpenAPI file.

The engine can also be called directly:

```python
from language_gpt import process

result = process("toi yeu viet nam")
print(result["text"])
```

### Cognitive Load Reducer

`clr.py` provides a standalone `CLR` utility for canonical JSON fingerprints,
function-aware LRU caching, state deltas, pruning, result verification, and
cache statistics:

```python
from clr import CLR

clr = CLR(cache_limit=256)
result = clr.process("total", {"values": [10, 20]}, lambda data: sum(data["values"]))
print(result["result"])  # 30
```

### Deploy on Railway

1. Create a Railway project from the `namchoinaet-cmd/Language-Gpt` GitHub
   repository and deploy the `main` branch.
2. Add `LANGUAGE_GPT_API_KEY` as a secret environment variable on the service.
3. Generate a public HTTPS domain and confirm `GET /health` returns
   `{"status":"online"}`.
4. Put that domain in the `servers` URL in `openapi.yaml`, then use the
   schema and the same bearer key in the custom GPT Action settings.

Keep the service to one replica because session context is stored in process
memory. Railway starts the service using the checked-in `Procfile`.
