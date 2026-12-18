"""On-disk artifact names that identify the lazily imported built-in backends.

Backend detection runs at every hub start. It only needs these file names, so the milvus, qdrant and pgvector
modules (and their imports) are not loaded for it; each of them takes its constant from here, so the name the
detector looks for and the name the backend writes cannot drift apart.
"""

MILVUS_DB_FILENAME = "milvus.db"
MILVUS_MARKER_FILENAME = "milvus_backend.json"
QDRANT_MARKER_FILENAME = "qdrant_backend.json"
PGVECTOR_MARKER_FILENAME = "pgvector_backend.json"

# name -> (files whose presence is an artifact when they are regular files, files that count if they exist at all)
LAZY_BACKEND_ARTIFACTS = {
    "milvus": ((MILVUS_MARKER_FILENAME,), (MILVUS_DB_FILENAME,)),
    "qdrant": ((QDRANT_MARKER_FILENAME,), ()),
    "pgvector": ((PGVECTOR_MARKER_FILENAME,), ()),
    "rust_exact": ((), ()),  # selected explicitly, not a separate disk format
}
