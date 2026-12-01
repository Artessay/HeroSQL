# Hero service

Install the repository with `pip install -e .`, start the Java logical-plan
service on port 8080, and ensure that the embedding model and matching `lope`
checkpoint configured in `services/semantic_checker.py` are available.

From the repository root, run Hero inside `app/` so its local imports resolve
correctly:

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 9312
```

For local development only, enable automatic reload:

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 9312 --reload
```

The semantic verification endpoint is `POST http://localhost:9312/hero`.
`GET http://localhost:9312/hero/metadata` reports the immutable embedding,
checkpoint, runtime class, verifier-source identity, and sqlplan executable-JAR
identity loaded by the process. Start sqlplan with `java -jar` before Hero;
Hero captures `GET http://localhost:8080/plan/metadata` once during startup.
If that identity is unavailable or malformed, the NL2SQL runner treats the
Hero identity as unknown and will not resume an existing Hero run.

By default the service loads `/data/google/embeddinggemma-300m`. Set
`HERO_EMBEDDING_MODEL_NAME` before startup to select another local encoder
with a matching checkpoint, for example `/data/Qwen/Qwen3-Embedding-0.6B`.
Hero uses a Hugging Face snapshot commit when available; for an ordinary local
directory it hashes the encoder and tokenizer files once during startup.
It currently resolves `db_name` under `data/bird/dev/dev_databases`, matching
the integrated runner's supported dataset for Hero-based strategies.
