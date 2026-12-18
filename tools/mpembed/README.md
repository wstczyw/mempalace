# mpembed: EmbeddingGemma q8 over an OpenAI-compatible /v1/embeddings (prototype)

Serves the same model, prefix, 384-dim truncation and L2 normalisation as `mempalace.embedding.EmbeddinggemmaONNX`
(measured cosine vs the local CPU embedder: min 1.000000 on 66 sentences), so a palace needs no re-embedding.
Transient only: no disk writes, request text never logged. Bearer key via `MPEMBED_API_KEY`.

Client side (hub): `embedding_model=openai-compat`, `embedding_api_url`, `embedding_api_model`, `embedding_api_key`,
plus `embedding_api_identity=embeddinggemma` (keep the palace's recorded identity) and optional
`embedding_api_fallback=local`. `MEMPALACE_SQLITE_EXACT_MMAP_DIR=<dir>` maps the int8 matrix from a file.

- `mpembed_server.py` – the service (`--provider cpu|cuda`; cpu is faster than cuda for the q8 graph)
- `parity.py` – cosine / latency / throughput check against the local embedder
- `hubtest.py` – isolated hub on a palace *copy*: memory, search and write timings (Windows)
