"""SQLite exact-vector backend for MemPalace.

This backend is intentionally simple and local-first. It is a correctness
backend, not a high-throughput ANN backend: vectors are stored as float32
blobs and query uses exact cosine distance over the matching collection.
Unfiltered query() ranks from the embedding column only (vectorized numpy),
hydrates the top-k documents afterwards, and caches the matrix on the
long-lived handle so a hub does not re-read every blob on the next search.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from ..lexical import FTS_STOP_WORDS, bm25_scores, tokenize
from ..stored_text import (
    decode_record,
    decode_value,
    encode_filter,
    index_text,
    prepare_stored_write,
)
from ..timeutil import recency_floor, recency_key, utc_now_iso as _utcnow
from . import _sqlite_snapshot as _snapshot
from ._filters import matches_where, matches_where_document, validate_where
from ._magic import has_sqlite_magic, read_header_fields
from ._numpy import np
from .base import (
    BackendClosedError,
    BackendError,
    BaseBackend,
    BaseCollection,
    CollectionNotInitializedError,
    DimensionMismatchError,
    GetResult,
    HealthStatus,
    LexicalHit,
    LexicalResult,
    PalaceNotFoundError,
    PalaceRef,
    QueryResult,
    UnsupportedCapabilityError,
    _IncludeSpec,
    validate_write_batch,
)

logger = logging.getLogger(__name__)

_DB_FILENAME = "sqlite_exact.sqlite3"
# Compared by immutable readers. A leaf commit does not change the SQLite
# header fields those readers already probe, and the filesystem clock can
# stamp the checkpoint with the same mtime as the previous one.
_WRITE_GENERATION_KEY = "write_generation"
_WRITE_GENERATION_SQL = "SELECT value FROM meta WHERE key = ?"


# Own-write journal: more changed ids than this since the cached matrix was built
# means a full reload is cheaper than patching.
_VECTOR_DELTA_MAX = 20000
_VECTOR_JOURNAL_KEEP = 10000
# Spare rows allocated behind a freshly loaded matrix (~25 MB at 768 dims).
_VECTOR_HEADROOM = 8192
# Rows per fetchmany() block when streaming a full vector load.
_LOAD_CHUNK_ROWS = 4096
# The cached matrix is int8 with one scale per dimension (a quarter of float32);
# a query ranks it approximately, then reranks the best rows on their float32
# vectors read back from SQLite. MEMPALACE_SQLITE_EXACT_CACHE=fp32 keeps the
# float32 matrix and ranks it directly.
_RERANK_MIN = 50
_INT8_MARGIN = 1.25


# MEMPALACE_SQLITE_EXACT_MMAP_DIR=<dir>: keep the int8 matrix in a file under <dir> mapped into
# the process instead of private heap memory. The OS page cache serves it, so the process's
# private bytes drop by the matrix size (~265 MB at 720k x 384) while scans read the same pages.
_MMAP_DIR_ENV = "MEMPALACE_SQLITE_EXACT_MMAP_DIR"
_MMAP_PREFIX = "mp_int8_"


def _map_int8(packed: np.ndarray) -> np.ndarray:
    """``packed`` moved into a file under MEMPALACE_SQLITE_EXACT_MMAP_DIR and mapped (else unchanged).

    Filling a fresh ``np.memmap`` row block by row block took ~5x longer than filling heap
    memory on Windows (53 s vs 11 s for 720k rows), so the matrix is built in heap and written
    out in one pass; the heap copy is released when the caller drops ``packed``.
    """
    directory = os.environ.get(_MMAP_DIR_ENV, "").strip()
    if not directory:
        return packed
    try:
        os.makedirs(directory, exist_ok=True)
        for stale in Path(directory).glob(_MMAP_PREFIX + "*.bin"):
            with contextlib.suppress(OSError):  # still mapped by a live process: leave it
                stale.unlink()
        path = os.path.join(directory, f"{_MMAP_PREFIX}{os.getpid()}_{time.time_ns()}.bin")
        packed.tofile(path)
        return np.memmap(path, dtype=np.int8, mode="r+", shape=packed.shape)
    except OSError:
        logger.warning("sqlite_exact: int8 memmap unavailable; using heap memory", exc_info=True)
        return packed


def _int8_cache_enabled() -> bool:
    return os.environ.get("MEMPALACE_SQLITE_EXACT_CACHE", "").strip().lower() != "fp32"


def _int8_peak(mat: np.ndarray) -> np.ndarray:
    """Largest |value| of each dimension over every row."""
    peak = np.zeros(mat.shape[1], dtype=np.float32)
    for start in range(0, mat.shape[0], _LOAD_CHUNK_ROWS):
        chunk = np.abs(mat[start : start + _LOAD_CHUNK_ROWS])
        np.maximum(peak, np.nan_to_num(chunk.max(axis=0), posinf=0.0), out=peak)
    return peak


def _scale_from_peak(peak: np.ndarray) -> np.ndarray:
    # The margin lets rows patched in later fit without a reload (see _apply_vector_delta).
    scale = peak * np.float32(_INT8_MARGIN / 127)
    scale[~(scale > 0) | ~np.isfinite(scale)] = 1.0
    return scale


def _int8_scale(mat: np.ndarray) -> np.ndarray:
    """Per-dimension scale: 127 covers the largest |value| of each dimension plus a margin."""
    return _scale_from_peak(_int8_peak(mat))


# An int8 value this large may belong to the row that sets a dimension's peak (the peak maps to 127 / margin).
_PEAK_HOLDER_Q = int(127 / _INT8_MARGIN) - 2


def _quantize(rows: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, bool]:
    """(int8 rows, whether every value fit the scale without clipping)."""
    with np.errstate(over="ignore", invalid="ignore"):
        q = np.nan_to_num(np.rint(rows / scale), nan=0.0, posinf=255.0, neginf=-255.0)
    fits = bool(np.all(np.abs(q) <= 127))
    return np.clip(q, -127, 127).astype(np.int8), fits


# Optional Rust scan (separate wheel, `i8scan`): same arithmetic over the same borrowed buffers, so the cache
# keeps patching rows in place. Absent or MEMPALACE_I8SCAN_THREADS=0 -> the numpy path below.
_I8SCAN = False  # False = not tried yet, None = unavailable
_I8SCAN_THREADS = 0


def _i8scan():
    """The ``i8scan`` module, or None. Imported on first use: at module import numpy is still the lazy proxy."""
    global _I8SCAN, _I8SCAN_THREADS
    if _I8SCAN is False:
        try:
            _I8SCAN_THREADS = int(os.environ.get("MEMPALACE_I8SCAN_THREADS", "2"))
            if _I8SCAN_THREADS < 1:
                raise ImportError
            try:
                from .. import i8scan  # bundled with the package
            except ImportError:
                import i8scan  # or installed next to it

            _I8SCAN = i8scan
        except Exception:
            _I8SCAN = None
    return _I8SCAN


def _approx_cosine_distances(
    mat: np.ndarray, query: np.ndarray, norms: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """1 - cos against the int8 matrix, dequantized one block at a time."""
    q = np.asarray(query, dtype=np.float32)
    qs = q * scale
    native = _i8scan()
    if native is not None and mat.flags.c_contiguous and mat.dtype == np.int8:
        out = np.empty(mat.shape[0], dtype=np.float32)
        native.approx_cosine_distances(
            mat, qs.astype(np.float32), norms, float(np.linalg.norm(q)), out, _I8SCAN_THREADS
        )
        return out
    dots = np.empty(mat.shape[0], dtype=np.float32)
    # Casting into one reused buffer is ~2.5x faster than a fresh astype() per block.
    buffer = np.empty((min(1024, mat.shape[0]), mat.shape[1]), dtype=np.float32)
    for start in range(0, mat.shape[0], len(buffer)):
        block = mat[start : start + len(buffer)]
        view = buffer[: len(block)]
        np.copyto(view, block, casting="unsafe")
        np.dot(view, qs, out=dots[start : start + len(block)])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        denom = norms * np.float32(np.linalg.norm(q))
        cos = np.zeros(dots.shape, dtype=np.float32)
        np.divide(dots, denom, out=cos, where=denom > 0)
    return np.nan_to_num(1.0 - cos, nan=1.0)


# Collections with fewer rows than this skip the shared FTS table (see _lexical_search_fts).
_FTS_MIN_ROWS = 20000


def _bump_write_generation(executor) -> None:
    """Advance the immutable-reader generation inside the open write transaction."""
    executor.execute(
        """
        INSERT INTO meta(key, value) VALUES (?, '1')
        ON CONFLICT(key) DO UPDATE SET
            value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
        """,
        (_WRITE_GENERATION_KEY,),
    )


def _writable(mat: np.ndarray, norms: np.ndarray):
    """(mat, norms) that can be patched in place.

    A snapshot is mapped read-only: a copy-on-write view would charge its whole size (~265 MB) to the process's
    private bytes. The first patch moves the matrix to a working file next to it (``work-<pid>-*.i8``, mapped
    read/write, so its pages are shared file cache and not committed memory); the snapshot files themselves are
    never written, so their CRCs stay valid. Working files are removed when the snapshot directory is pruned,
    when a snapshot loads successfully (leftovers of a killed process), and before the next one is made.
    """
    base = mat.base if isinstance(mat.base, np.ndarray) else mat
    if base.flags.writeable:
        return mat, norms
    n = mat.shape[0]
    directory = os.path.dirname(getattr(base, "filename", None) or "") or None
    if directory is None:
        return np.array(mat), np.array(norms)
    _snapshot.remove_work_files(directory)
    path = os.path.join(directory, f"work-{os.getpid()}-{time.time_ns()}.i8")
    work = np.memmap(path, dtype=np.int8, mode="w+", shape=base.shape)
    for start in range(0, base.shape[0], 1 << 16):
        work[start : start + (1 << 16)] = base[start : start + (1 << 16)]
    nbase = norms.base if isinstance(norms.base, np.ndarray) else norms
    norm_heap = np.array(nbase)
    return work[:n], norm_heap[: norms.shape[0]]


def _grow_rows(mat: np.ndarray, norms: np.ndarray, extra: int, dim: int):
    """Return (mat, norms) with ``extra`` more rows; copies only without headroom."""
    n = mat.shape[0]

    def room(view: np.ndarray, rows: int) -> Optional[np.ndarray]:
        base = view.base
        if (
            isinstance(base, np.ndarray)
            and base.shape[0] >= rows
            and base.shape[1:] == view.shape[1:]
            and base.__array_interface__["data"][0] == view.__array_interface__["data"][0]
        ):
            return base[:rows]
        return None

    grown, grown_norms = room(mat, n + extra), room(norms, n + extra)
    if grown is not None and grown_norms is not None:
        return grown, grown_norms
    buffer = np.empty((n + extra + _VECTOR_HEADROOM, dim), dtype=mat.dtype)
    buffer[:n] = mat
    norm_buffer = np.empty(n + extra + _VECTOR_HEADROOM, dtype=np.float32)
    norm_buffer[:n] = norms
    return buffer[: n + extra], norm_buffer[: n + extra]


def _grow_buffers(buffer: np.ndarray, norm_buffer: np.ndarray, n: int):
    """Enlarge a streaming-load buffer that ran out of rows (concurrent inserts)."""
    cap = n + _VECTOR_HEADROOM
    grown = np.empty((cap, buffer.shape[1]), dtype=np.float32)
    grown[:n] = buffer[:n]
    norms = np.empty(cap, dtype=np.float32)
    norms[:n] = norm_buffer[:n]
    return grown, norms


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj or {}, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _json_loads(text: str | None) -> dict:
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _as_vector_array(vector: list[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("embedding must be a non-empty 1D vector")
    return arr


def _decode_vector(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    return np.frombuffer(blob, dtype=np.float32).astype(float).tolist()


def _decode_array(blob: bytes | None) -> Optional[np.ndarray]:
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size == 0:
        return None
    return arr


_FACET_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CACHED_META_KEYS = frozenset({"wing", "room", "source_file"})
# Palace loci. VIRTUAL generated columns + one composite index give
# structured access (status, list_drawers where, graph_stats) without
# rewriting the embedding blob table. Mirrors mempalace-structural's
# "search the wing/room, not the whole palace" — as a sqlite index.
_LOCUS_FIELDS = ("wing", "room", "hall")
_LOCUS_INDEX = "idx_documents_coll_wing_room_hall"
# Expression index for closet-enrichment ``get(where={source_file})``.
# Locus columns stay wing/room/hall (low-cardinality facets); source_file
# is high-cardinality and stays in metadata_json.
_SOURCE_FILE_INDEX = "idx_documents_coll_source_file"
# Expression indexes for ``get_recent``: newest ``filed_at`` overall, and
# within a wing (wake-up scopes to the wing's alias set). Both carry ``id``
# so the ordering reads never touch the rows.
_FILED_AT_INDEX = "idx_documents_coll_filed_at"
_WING_FILED_AT_INDEX = "idx_documents_coll_wing_filed_at"
# Both current drawer chunks and legacy diary chunks resolve through these
# high-cardinality metadata keys. Indexes are additive, like source_file.
_PARENT_ID_KEYS = ("parent_drawer_id", "parent_entry_id")


def _json_field_sql(key: str, *, locus_columns: bool = True) -> str:
    """SQL expression for a metadata key; locus fields are real columns."""
    if locus_columns and key in _LOCUS_FIELDS:
        return key
    return f"json_extract(metadata_json, '$.{key}')"


def _document_column_names(conn: sqlite3.Connection) -> set[str]:
    """Column names including VIRTUAL generated columns.

    ``PRAGMA table_info`` omits VIRTUAL generated columns on some SQLite
    builds; ``table_xinfo`` reports them (hidden=2).
    """
    try:
        rows = conn.execute("PRAGMA table_xinfo(documents)").fetchall()
    except sqlite3.OperationalError:
        rows = conn.execute("PRAGMA table_info(documents)").fetchall()
    return {row[1] for row in rows}


def _documents_has_locus_columns(conn: sqlite3.Connection) -> bool:
    return set(_LOCUS_FIELDS) <= _document_column_names(conn)


def _where_uses_only_cached_keys(where: Optional[dict]) -> bool:
    """True when ``where`` can be evaluated against the cached wing/room/source_file."""
    if not where:
        return True
    if not isinstance(where, dict):
        return False
    if list(where.keys()) == ["$and"]:
        return all(_where_uses_only_cached_keys(child) for child in (where["$and"] or []))
    for key, expected in where.items():
        if key.startswith("$") or key not in _CACHED_META_KEYS or isinstance(expected, dict):
            return False
    return True


def _equality_where_sql(
    where: Optional[dict], *, locus_columns: bool = True
) -> Optional[tuple[str, list]]:
    """Push equality, ``$eq`` / ``$in`` and ``$and`` of them into SQL, else ``None``.

    ``None`` means the filter needs the Python ``matches_where`` path
    (``$or``, comparisons, ``$contains``, ``None`` operands, non-identifier keys).
    """
    if not where:
        return "1=1", []
    if not isinstance(where, dict):
        return None
    if list(where.keys()) == ["$and"]:
        clauses = []
        params: list = []
        for child in where["$and"] or []:
            part = _equality_where_sql(child, locus_columns=locus_columns)
            if part is None:
                return None
            sql, child_params = part
            clauses.append(f"({sql})")
            params.extend(child_params)
        return (" AND ".join(clauses) if clauses else "1=1"), params
    clauses = []
    params = []
    for key, expected in where.items():
        if key.startswith("$") or not _FACET_FIELD_RE.match(key):
            return None
        # Generated locus columns have TEXT affinity. Numeric predicates
        # must inspect the original JSON type, not coerce 1 into "1".
        expr = _json_field_sql(
            key, locus_columns=locus_columns and _text_equality_operand(expected)
        )
        if not isinstance(expected, dict):
            if not _pushable_scalar(expected):
                return None
            clauses.append(f"{expr} = ?")
            params.append(encode_filter(expected))
            continue
        # ``$eq`` / ``$in`` of scalars push down; ``None`` stays in Python,
        # where it also matches a missing key.
        if len(expected) != 1:
            return None
        ((op, operand),) = expected.items()
        if op == "$eq" and _pushable_scalar(operand):
            clauses.append(f"{expr} = ?")
            params.append(encode_filter(expected)["$eq"])
        elif (
            op == "$in"
            and isinstance(operand, (list, tuple))
            and len(operand) <= _MAX_PUSHED_IN
            and all(_pushable_scalar(value) for value in operand)
        ):
            if not operand:
                clauses.append("0=1")
                continue
            clauses.append(f"{expr} IN ({','.join('?' for _ in operand)})")
            params.extend(encode_filter(expected)["$in"])
        else:
            return None
    return (" AND ".join(clauses) if clauses else "1=1"), params


_MAX_PUSHED_IN = 500


def _text_equality_operand(value) -> bool:
    if isinstance(value, dict):
        if list(value) == ["$eq"]:
            value = value["$eq"]
        elif list(value) == ["$in"]:
            values = value["$in"]
            return isinstance(values, (list, tuple)) and all(isinstance(v, str) for v in values)
    return isinstance(value, str)


def _pushable_scalar(value) -> bool:
    return isinstance(value, (str, int, float)) and not (
        isinstance(value, float) and value != value
    )


def _get_where_sql(where, *, collection_id, locus_columns):
    """Push equality disjunctions as a union of collection-scoped row lookups.

    A plain ``collection_id = ? AND (a = ? OR b = ?)`` can make SQLite
    scan every row in the collection despite indexes on both fields. Each
    arm instead seeks its own index. The arms join with UNION ALL: ``rowid
    IN`` already counts a row matched by two arms once, and SQLite 3.53
    plans a plain UNION as a rowid-ordered merge that scans the collection. The caller orders and paginates the combined result.
    Unsupported predicates retain the decoded Python filter path.
    """
    if not isinstance(where, dict) or list(where) != ["$or"]:
        return _equality_where_sql(where, locus_columns=locus_columns)
    children = where["$or"] or []
    if not isinstance(children, list) or len(children) > 100:
        return None  # stay below SQLite's compound SELECT limit
    arms = []
    params = []
    for child in children:
        part = _equality_where_sql(child, locus_columns=locus_columns)
        if part is None:
            return None
        sql, values = part
        arms.append(f"SELECT rowid FROM documents WHERE collection_id = ? AND ({sql})")
        params.extend([collection_id, *values])
    if not arms:
        return "0=1", []
    return "rowid IN (" + " UNION ALL ".join(arms) + ")", params


def _cosine_distances(
    mat: np.ndarray, query: np.ndarray, norms: Optional[np.ndarray] = None
) -> np.ndarray:
    """Exact cosine distance (1 - cos) for every row of ``mat`` vs ``query``."""
    q = np.asarray(query, dtype=np.float32)
    if mat.size == 0:
        return np.zeros((0,), dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        q_norm = float(np.linalg.norm(q))
        if norms is None:
            norms = np.linalg.norm(mat, axis=1)
        denom = norms * q_norm
        dots = mat @ q
        cos = np.zeros(dots.shape, dtype=np.float32)
        np.divide(dots, denom, out=cos, where=denom > 0)
    # Finite float32 inputs can still overflow or underflow intermediate
    # products. Recompute only affected rows in float64; ordinary embeddings
    # retain the cached float32 path and zero vectors retain distance one.
    unsafe = (~np.isfinite(denom)) | (~np.isfinite(dots)) | (denom < np.finfo(np.float32).tiny)
    if np.any(unsafe):
        wide = mat[unsafe].astype(np.float64)
        wide_q = q.astype(np.float64)
        wide_denom = np.linalg.norm(wide, axis=1) * np.linalg.norm(wide_q)
        wide_cos = np.zeros(len(wide), dtype=np.float64)
        np.divide(wide @ wide_q, wide_denom, out=wide_cos, where=wide_denom > 0)
        cos[unsafe] = wide_cos
    np.clip(cos, -1.0, 1.0, out=cos)
    return 1.0 - cos


# Registry rows (convo miner, ``_reg_`` ids) and sentinels (format miner,
# ``sentinel_`` ids) are the only bookkeeping rows; ids.py and format_miner.py
# are their only writers. Each prefix is an id range: the next string above
# ``_reg_`` / ``sentinel_`` is the same text ending one byte higher.
_BOOKKEEPING_ID_RANGES = (("_reg_", "_reg`"), ("sentinel_", "sentinel`"))


def _locus_counts_minus_bookkeeping(conn, collection_id):
    """Wing/room tally from the locus index alone, bookkeeping rows subtracted.

    ``GROUP BY wing, room`` is a covering-index scan. The old filter read
    ``metadata_json`` of every row (twice). The few bookkeeping rows are found
    by id range on the primary key and taken off their own group.
    """
    counts: dict[tuple, int] = {}
    # One read snapshot: a miner committing a registry row between the two
    # reads would otherwise be subtracted from a group never counted.
    conn.execute("BEGIN")
    try:
        for wing, room, n in conn.execute(
            "SELECT wing, room, COUNT(*) FROM documents WHERE collection_id = ? GROUP BY 1, 2",
            (collection_id,),
        ):
            counts[(wing, room)] = int(n)
        for lo, hi in _BOOKKEEPING_ID_RANGES:
            for wing, room in conn.execute(
                "SELECT wing, room FROM documents WHERE collection_id = ? AND id >= ? AND id < ?",
                (collection_id, lo, hi),
            ):
                counts[(wing, room)] = counts.get((wing, room), 0) - 1
    finally:
        conn.execute("ROLLBACK")
    wing_rooms: dict[str, dict[str, int]] = {}
    total = 0
    for (wing, room), n in counts.items():
        if n <= 0:
            continue
        wkey = "?" if wing is None else str(decode_value(wing))
        rkey = "?" if room is None else str(decode_value(room))
        dest = wing_rooms.setdefault(wkey, {})
        dest[rkey] = dest.get(rkey, 0) + n
        total += n
    return total, wing_rooms


_DATA_VERSION_CONNS: dict[str, tuple] = {}
_DATA_VERSION_LOCK = threading.Lock()


def sqlite_data_version(palace_path: str):
    """Change stamp for the palace file, or ``None`` when it cannot be read.

    ``PRAGMA data_version`` moves whenever another connection commits, WAL
    included, which a file stat misses. It is per connection, so one
    read-only connection per palace stays open; the stamp also carries that
    connection's serial and the file's inode so a reopen or a swapped file
    never reads as unchanged.
    """
    palace_path = os.path.realpath(palace_path)
    db_path = os.path.join(palace_path, _DB_FILENAME)
    try:
        try:
            ino = os.stat(db_path).st_ino
        except OSError:
            _drop_data_version_connection(palace_path)  # release the handle of a deleted file
            return None
        with _DATA_VERSION_LOCK:
            entry = _DATA_VERSION_CONNS.get(palace_path)
            if entry is None or entry[1] != ino:
                if entry is not None:
                    with contextlib.suppress(sqlite3.Error):
                        entry[0].close()
                conn = sqlite3.connect(
                    Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False
                )
                conn.execute("PRAGMA busy_timeout=2000")
                entry = (conn, ino, time.monotonic_ns())
                _DATA_VERSION_CONNS[palace_path] = entry
            return entry[2], entry[1], entry[0].execute("PRAGMA data_version").fetchone()[0]
    except (OSError, sqlite3.Error):
        return None


def _drop_data_version_connection(palace_path: str) -> None:
    with _DATA_VERSION_LOCK:
        entry = _DATA_VERSION_CONNS.pop(palace_path, None)
    if entry is not None:
        with contextlib.suppress(sqlite3.Error):
            entry[0].close()


def close_data_version_connections() -> None:
    """Close every cached connection (tests, shutdown, a palace swap)."""
    for path in list(_DATA_VERSION_CONNS):
        _drop_data_version_connection(path)


def sqlite_wing_room_counts(
    palace_path: str, collection_name: str
) -> Optional[tuple[int, dict[str, dict[str, int]]]]:
    """Tally drawers by wing/room from ``sqlite_exact.sqlite3`` without paging.

    Returns ``(total, {wing: {room: count}})`` or ``None`` when the read
    cannot be trusted. ``None``/missing wing-or-room values are stored as
    ``"?"`` so ``mcp_server._sqlite_taxonomy`` can map them to ``"unknown"``.
    """
    db_path = os.path.join(palace_path, _DB_FILENAME)
    if not os.path.isfile(db_path):
        return None
    try:
        db_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            conn.execute("PRAGMA busy_timeout=2000")
            row = conn.execute(
                "SELECT id FROM collections WHERE name = ?",
                (collection_name,),
            ).fetchone()
            if row is None:
                return None
            collection_id = int(row[0])
            locus = _documents_has_locus_columns(conn)
            if locus:
                return _locus_counts_minus_bookkeeping(conn, collection_id)
            # Registry rows and sentinels track sources; they are not drawers.
            not_bookkeeping = (
                "COALESCE(json_extract(metadata_json, '$.ingest_mode'), '') != 'registry'"
                " AND COALESCE(json_extract(metadata_json, '$.is_sentinel'), 0)"
                " NOT IN (1, 'true', 'True', '1')"
            )
            total_row = conn.execute(
                f"SELECT COUNT(*) FROM documents WHERE collection_id = ? AND {not_bookkeeping}",
                (collection_id,),
            ).fetchone()
            total = int(total_row[0]) if total_row and total_row[0] is not None else 0
            wing_rooms: dict[str, dict[str, int]] = {}
            wing_expr = "json_extract(metadata_json, '$.wing')"
            room_expr = "json_extract(metadata_json, '$.room')"
            for wing, room, n in conn.execute(
                f"""
                SELECT {wing_expr}, {room_expr}, COUNT(*)
                FROM documents
                WHERE collection_id = ? AND {not_bookkeeping}
                GROUP BY 1, 2
                """,
                (collection_id,),
            ):
                wkey = "?" if wing is None else str(decode_value(wing))
                rkey = "?" if room is None else str(decode_value(room))
                dest = wing_rooms.setdefault(wkey, {})
                dest[rkey] = dest.get(rkey, 0) + int(n)
            return total, wing_rooms
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def sqlite_wing_source_counts(palace_path: str, collection_name: str) -> Optional[list[tuple]]:
    """Grouped ``(wing, source_file, n)`` for transcript-mined drawers, or ``None``.

    Scoped to ``collection_name``: drawers and closets share the
    ``documents`` table, and counting both would double every project.
    Only rows whose ``source_file`` sits under a Claude Code projects
    directory or a Codex sessions directory are returned; that is what
    ``mempalace audit`` needs to see whether one wing mixes several
    projects, and what ``wings split`` plans over.
    """
    db_path = os.path.join(palace_path, _DB_FILENAME)
    if not os.path.isfile(db_path):
        return None
    try:
        db_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            conn.execute("PRAGMA busy_timeout=2000")
            row = conn.execute(
                "SELECT id FROM collections WHERE name = ?", (collection_name,)
            ).fetchone()
            if row is None:
                return None
            wing_expr = (
                "wing"
                if _documents_has_locus_columns(conn)
                else "json_extract(metadata_json, '$.wing')"
            )
            rows = list(
                conn.execute(
                    f"""
                    SELECT {wing_expr}, json_extract(metadata_json, '$.source_file'), COUNT(*)
                    FROM documents
                    WHERE collection_id = ?
                      AND (json_extract(metadata_json, '$.source_file') LIKE '%.claude%projects%'
                           OR json_extract(metadata_json, '$.source_file') LIKE '%.codex%sessions%')
                    GROUP BY 1, 2
                    """,
                    (int(row[0]),),
                )
            )
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return [(decode_value(wing), decode_value(source), n) for wing, source, n in rows]


def sqlite_room_wing_hall_counts(palace_path: str, collection_name: str) -> Optional[list[tuple]]:
    """Grouped ``(room, wing, hall, n, last_date)`` rows, or ``None``.

    ``last_date`` is the newest ``date`` metadata value in the group — enough
    for ``find_tunnels``' ``recent`` field without paging every drawer.
    """
    db_path = os.path.join(palace_path, _DB_FILENAME)
    if not os.path.isfile(db_path):
        return None
    try:
        db_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            conn.execute("PRAGMA busy_timeout=2000")
            row = conn.execute(
                "SELECT id FROM collections WHERE name = ?",
                (collection_name,),
            ).fetchone()
            if row is None:
                return None
            collection_id = int(row[0])
            locus = _documents_has_locus_columns(conn)
            room_expr = "room" if locus else "json_extract(metadata_json, '$.room')"
            wing_expr = "wing" if locus else "json_extract(metadata_json, '$.wing')"
            hall_expr = "hall" if locus else "json_extract(metadata_json, '$.hall')"
            rows = list(
                conn.execute(
                    f"""
                    SELECT {room_expr}, {wing_expr}, {hall_expr}, COUNT(*),
                           COALESCE(MAX(json_extract(metadata_json, '$.date')), '')
                    FROM documents
                    WHERE collection_id = ?
                    GROUP BY 1, 2, 3
                    """,
                    (collection_id,),
                )
            )
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return [
        (decode_value(room), decode_value(wing), decode_value(hall), n, decode_value(last))
        for room, wing, hall, n, last in rows
    ]


class _SnapshotChanged(Exception):
    """Retry the complete exact query after a concurrent database change."""


class _SQLiteExactHandle:
    def __init__(
        self,
        conn: sqlite3.Connection,
        lock: threading.RLock,
        palace_path: str,
        *,
        read_only: bool = False,
        immutable: bool = False,
    ):
        self.conn = conn
        self.lock = lock
        self.palace_path = palace_path
        self.read_only = read_only
        # True when opened with ``immutable=1`` because no WAL existed at connect
        # time. Reopen after an active WAL appears or the main file changes;
        # a writer may commit and remove its sidecars between searches.
        self.immutable = immutable
        self.immutable_signature = None
        self.has_dimension_column = True
        self.has_locus_columns = True
        self.closed = False
        self.retired = False
        self.lifetime = None
        # collection_id -> (ids, matrix, norms, mini-metadata, int8 scale or None
        # for a float32 matrix). Filled lazily
        # by query() so a long-lived hub does not re-read every embedding blob
        # on the next search. Mini-metadata is wing/room/source_file for
        # ``_vector_stamp`` = (data_version, write_generation) the cache matches;
        # a commit moves it and ``_sync_vector_cache`` patches or drops the cache.
        self._vector_cache: dict[
            int, tuple[list[str], np.ndarray, np.ndarray, list[dict], Optional[np.ndarray]]
        ] = {}
        self._vector_stamp: Optional[tuple[int, Optional[int]]] = None
        # collection name -> the on-disk snapshot this handle journals its commits to (see _sqlite_snapshot).
        self._snapshots: dict[str, _snapshot.SnapshotState] = {}
        # collection_id -> change-log position (mp_snapshot_changes.seq) the cached matrix is current to, and the
        # trigger epoch it was read under. Set only while snapshot mode is on; a cache without a position is
        # synced from the in-process journal alone, as before.
        self._cache_seq: dict[int, int] = {}
        self._log_epoch: Optional[str] = None
        # collection_id -> per-dimension max |value| the cached scale was derived from, and whether the cache's
        # scale is still exactly what a fresh full load of the current rows would compute. A patch that could
        # move a peak clears the flag (the live cache keeps its old scale, as before); a snapshot is only
        # written or replayed while the flag holds, so a snapshot start ranks exactly like a full-scan start.
        self._cache_peak: dict[int, np.ndarray] = {}
        self._scale_exact: dict[int, bool] = {}
        # Ids named by the write in progress; None = the write did not say.
        self._write_touched: Optional[set[str]] = None
        # collection_id -> name, so the background warmer can rebuild each entry.
        self._vector_cache_names: dict[int, str] = {}
        # Native accelerators share one versioned index per collection across
        # the short-lived wrappers created by application searches.
        self._native_cache: dict[str, tuple[tuple, Any]] = {}


def _ensure_snapshot_triggers(handle) -> str:
    """'ok' when the change-log triggers are in place and match, 'installed' when this call had to
    (re)install them (a snapshot or live cache taken before cannot be trusted: new epoch), or
    'unavailable' (read-only handle without them, or the install failed)."""
    conn = handle.conn
    try:
        with handle.lock:
            state = _snapshot.triggers_state(conn)
            if state == "ok":
                return "ok"
            if handle.read_only:
                return "unavailable"
            _snapshot.install_triggers(conn)
            return "installed"
    except sqlite3.Error:
        logger.warning("sqlite_exact snapshot triggers unavailable", exc_info=True)
        return "unavailable"


class SQLiteExactCollection(BaseCollection):
    def __init__(
        self,
        handle: _SQLiteExactHandle,
        collection_name: str,
        backend: Optional[SQLiteExactBackend] = None,
    ):
        self._handle = handle
        self._collection_name = collection_name
        self._backend = backend
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed or self._handle.closed:
            raise BackendClosedError("SQLiteExactCollection has been closed")

    def _refresh_read_handle(self) -> None:
        if not self._closed and self._handle.read_only and self._backend is not None:
            with self._backend._clients_lock:
                path = self._handle.palace_path
                # Explicit close_palace ends this lifetime, even if a newer
                # collection has since reopened the same directory.
                if self._backend._palace_lifetimes.get(path) is self._handle.lifetime:
                    self._handle = self._backend._connect(path, create=False, read_only=True)

    @contextlib.contextmanager
    def _write_lock(self):
        """Serialize this handle before taking process-wide writer ownership.

        ``mine_palace_lock`` grants cross-thread re-entrant access whenever
        this process already owns the palace. Taking it before ``handle.lock``
        lets a waiting thread consume that re-entrant credit, outlive the
        thread that owns the OS lease, and then mutate after the lease has been
        released. The handle mutex must therefore be the outer context.
        """
        # Late import avoids a palace.py -> backend -> palace.py cycle.
        from ..palace import mine_palace_lock

        with self._handle.lock:
            self._ensure_open()
            with mine_palace_lock(self._handle.palace_path):
                yield

    @contextlib.contextmanager
    def _cursor(self, *, write: bool = False):
        self._refresh_read_handle()
        serialization = self._write_lock() if write else self._handle.lock
        with serialization:
            self._ensure_open()
            if write:
                self._handle._write_touched = None
            cur = self._handle.conn.cursor()
            try:
                yield cur
            except Exception:
                self._handle.conn.rollback()
                raise
            else:
                # No-op write cursors never start a transaction. Bumping them
                # would drop a warm immutable snapshot that still matches disk.
                generation = None
                if write and self._handle.conn.in_transaction:
                    _bump_write_generation(cur)
                    row = cur.execute(_WRITE_GENERATION_SQL, (_WRITE_GENERATION_KEY,)).fetchone()
                    generation = int(row[0])
                    # Before commit: a reader that sees the commit must find the entry.
                    if self._backend is not None:
                        self._backend._journal_add(
                            self._handle.palace_path,
                            generation,
                            self._collection_name,
                            self._handle._write_touched,
                        )
                try:
                    self._handle.conn.commit()
                except Exception:
                    if generation is not None and self._backend is not None:
                        self._backend._journal_discard(self._handle.palace_path, generation)
                    raise
                if write:
                    self._handle._native_cache.clear()
            finally:
                cur.close()

    def _touch(self, ids) -> None:
        """Name the drawer ids this write changes so readers can patch, not reload."""
        self._handle._write_touched = (self._handle._write_touched or set()) | set(ids)

    def _collection_id(self, cur) -> int:
        row = cur.execute(
            "SELECT id FROM collections WHERE name = ?",
            (self._collection_name,),
        ).fetchone()
        if row is None:
            raise CollectionNotInitializedError(self._collection_name)
        return int(row[0])

    def _collection_dimension(self, cur, collection_id: int) -> Optional[int]:
        if not self._handle.has_dimension_column:
            row = cur.execute(
                "SELECT dim FROM documents WHERE collection_id = ? ORDER BY rowid LIMIT 1",
                (collection_id,),
            ).fetchone()
            return int(row[0]) if row is not None else None
        row = cur.execute(
            "SELECT dimension FROM collections WHERE id = ?",
            (collection_id,),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        return int(row[0])

    def _ensure_collection_dimension(self, cur, collection_id: int, dims: list[int]) -> None:
        distinct = {int(dim) for dim in dims}
        if not distinct:
            return
        if len(distinct) > 1:
            raise DimensionMismatchError(
                f"sqlite_exact collection {self._collection_name!r} cannot mix "
                f"embedding dimensions {sorted(distinct)}"
            )
        dim = distinct.pop()
        stored = self._collection_dimension(cur, collection_id)
        if stored is None:
            cur.execute(
                "UPDATE collections SET dimension = ? WHERE id = ?",
                (dim, collection_id),
            )
        elif stored != dim:
            raise DimensionMismatchError(
                f"sqlite_exact collection {self._collection_name!r} expects "
                f"embedding dimension {stored}, got {dim}"
            )

    def _fts_available(self, cur) -> bool:
        row = cur.execute("SELECT value FROM meta WHERE key = 'fts5_available'").fetchone()
        return bool(row and row[0] == "1")

    def _embedder_meta_key(self) -> str:
        return f"embedder_model:{self._collection_name}"

    def get_stored_embedder_identity(self):
        from .base import EmbedderIdentity

        with self._cursor() as cur:
            try:
                cid = self._collection_id(cur)
            except CollectionNotInitializedError:
                return None
            row = cur.execute(
                "SELECT value FROM meta WHERE key = ?",
                (self._embedder_meta_key(),),
            ).fetchone()
            if not row or not row[0]:
                return None
            dim = self._collection_dimension(cur, cid) or 0
            return EmbedderIdentity(model_name=str(row[0]), dimension=int(dim))

    def set_embedder_identity(self, identity) -> None:
        if not identity or not identity.model_name:
            return
        with self._cursor(write=True) as cur:
            self._touch(())
            cur.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (self._embedder_meta_key(), str(identity.model_name)),
            )

    def _replace_fts(
        self,
        cur,
        collection_id: int,
        doc_id: str,
        document: str,
        *,
        doc_rowid: Optional[int] = None,
        existed: bool = True,
        fts_enabled: Optional[bool] = None,
    ) -> None:
        if fts_enabled is None:
            fts_enabled = self._fts_available(cur)
        if not fts_enabled:
            return
        document = index_text(document)
        if doc_rowid is None:
            row = cur.execute(
                "SELECT rowid FROM documents WHERE collection_id = ? AND id = ?",
                (collection_id, doc_id),
            ).fetchone()
            if row is not None:
                doc_rowid = int(row[0])
        if doc_rowid is not None:
            if existed:
                cur.execute("DELETE FROM docs_fts WHERE rowid = ?", (doc_rowid,))
            cur.execute(
                "INSERT INTO docs_fts(rowid, collection_id, doc_id, document) VALUES (?, ?, ?, ?)",
                (doc_rowid, collection_id, doc_id, document),
            )
        else:
            cur.execute(
                "DELETE FROM docs_fts WHERE collection_id = ? AND doc_id = ?",
                (collection_id, doc_id),
            )
            cur.execute(
                "INSERT INTO docs_fts(collection_id, doc_id, document) VALUES (?, ?, ?)",
                (collection_id, doc_id, document),
            )

    def add(self, *, documents, ids, metadatas=None, embeddings=None):
        validate_write_batch(ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        if embeddings is None:
            raise ValueError("sqlite_exact requires explicit embeddings")
        documents, ids, metadatas = prepare_stored_write(
            documents, ids, metadatas or [{} for _ in ids]
        )
        now = _utcnow()
        with self._cursor(write=True) as cur:
            self._touch(ids)
            collection_id = self._collection_id(cur)
            prepared = []
            for doc_id, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
                arr = _as_vector_array(emb)
                prepared.append((doc_id, doc, meta, arr.tobytes(), int(arr.size)))
            self._ensure_collection_dimension(cur, collection_id, [item[4] for item in prepared])
            fts_enabled = self._fts_available(cur)
            for doc_id, doc, meta, emb_blob, dim in prepared:
                cur.execute(
                    """
                    INSERT INTO documents
                        (collection_id, id, document, metadata_json, embedding, dim, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        collection_id,
                        doc_id,
                        doc,
                        _json_dumps(meta),
                        emb_blob,
                        dim,
                        now,
                        now,
                    ),
                )
                self._replace_fts(
                    cur,
                    collection_id,
                    doc_id,
                    doc,
                    doc_rowid=int(cur.lastrowid),
                    existed=False,
                    fts_enabled=fts_enabled,
                )

    def upsert(self, *, documents, ids, metadatas=None, embeddings=None):
        validate_write_batch(ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        if embeddings is None:
            raise ValueError("sqlite_exact requires explicit embeddings")
        documents, ids, metadatas = prepare_stored_write(
            documents, ids, metadatas or [{} for _ in ids]
        )
        now = _utcnow()
        with self._cursor(write=True) as cur:
            self._touch(ids)
            collection_id = self._collection_id(cur)
            prepared = []
            for doc_id, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
                arr = _as_vector_array(emb)
                prepared.append((doc_id, doc, meta, arr.tobytes(), int(arr.size)))
            self._ensure_collection_dimension(cur, collection_id, [item[4] for item in prepared])
            fts_enabled = self._fts_available(cur)
            for doc_id, doc, meta, emb_blob, dim in prepared:
                existing = cur.execute(
                    "SELECT rowid FROM documents WHERE collection_id = ? AND id = ?",
                    (collection_id, doc_id),
                ).fetchone()
                if existing is None:
                    cur.execute(
                        """
                        INSERT INTO documents
                            (collection_id, id, document, metadata_json, embedding, dim, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            collection_id,
                            doc_id,
                            doc,
                            _json_dumps(meta),
                            emb_blob,
                            dim,
                            now,
                            now,
                        ),
                    )
                    self._replace_fts(
                        cur,
                        collection_id,
                        doc_id,
                        doc,
                        doc_rowid=int(cur.lastrowid),
                        existed=False,
                        fts_enabled=fts_enabled,
                    )
                else:
                    doc_rowid = int(existing[0])
                    cur.execute(
                        """
                        UPDATE documents
                        SET document = ?, metadata_json = ?, embedding = ?, dim = ?, updated_at = ?
                        WHERE rowid = ?
                        """,
                        (
                            doc,
                            _json_dumps(meta),
                            emb_blob,
                            dim,
                            now,
                            doc_rowid,
                        ),
                    )
                    self._replace_fts(
                        cur,
                        collection_id,
                        doc_id,
                        doc,
                        doc_rowid=doc_rowid,
                        existed=True,
                        fts_enabled=fts_enabled,
                    )

    def update(self, *, ids, documents=None, metadatas=None, embeddings=None):
        if documents is None and metadatas is None and embeddings is None:
            raise ValueError("update requires at least one of documents, metadatas, embeddings")
        n = len(ids)
        for label, value in (
            ("documents", documents),
            ("metadatas", metadatas),
            ("embeddings", embeddings),
        ):
            if value is not None and len(value) != n:
                raise ValueError(f"{label} length {len(value)} does not match ids length {n}")
        documents, ids, metadatas = prepare_stored_write(documents, ids, metadatas)
        with self._cursor(write=True) as cur:
            self._touch(ids)
            collection_id = self._collection_id(cur)
            if documents is None and embeddings is None:
                # Metadata-only update (a wing or room move): merge the JSON
                # and leave the document, its embedding and its FTS row alone.
                # Rewriting the FTS row per drawer made a 240k-row wing split
                # run at ~1k rows/min; this path is one UPDATE per row.
                now = _utcnow()
                params = []
                for idx, doc_id in enumerate(ids):
                    row = cur.execute(
                        "SELECT metadata_json FROM documents WHERE collection_id = ? AND id = ?",
                        (collection_id, doc_id),
                    ).fetchone()
                    if row is None:
                        continue
                    meta = _json_loads(row[0])
                    meta.update(metadatas[idx] or {})
                    params.append((_json_dumps(meta), now, collection_id, doc_id))
                cur.executemany(
                    "UPDATE documents SET metadata_json = ?, updated_at = ? "
                    "WHERE collection_id = ? AND id = ?",
                    params,
                )
                return
            updates = []
            for idx, doc_id in enumerate(ids):
                row = cur.execute(
                    """
                    SELECT rowid, document, metadata_json, embedding, dim
                    FROM documents
                    WHERE collection_id = ? AND id = ?
                    """,
                    (collection_id, doc_id),
                ).fetchone()
                if row is None:
                    continue
                doc_rowid = int(row[0])
                doc = documents[idx] if documents is not None else row[1]
                meta = _json_loads(row[2])
                if metadatas is not None:
                    meta.update(metadatas[idx] or {})
                if embeddings is not None:
                    arr = _as_vector_array(embeddings[idx])
                    emb_blob = arr.tobytes()
                    dim = int(arr.size)
                else:
                    emb_blob = row[3]
                    dim = row[4]
                updates.append((doc_rowid, doc_id, doc, meta, emb_blob, dim))
            if embeddings is not None:
                self._ensure_collection_dimension(cur, collection_id, [item[5] for item in updates])
            fts_enabled = self._fts_available(cur) if documents is not None else False
            for doc_rowid, doc_id, doc, meta, emb_blob, dim in updates:
                cur.execute(
                    """
                    UPDATE documents
                    SET document = ?, metadata_json = ?, embedding = ?, dim = ?, updated_at = ?
                    WHERE rowid = ?
                    """,
                    (doc, _json_dumps(meta), emb_blob, dim, _utcnow(), doc_rowid),
                )
                if documents is not None:
                    self._replace_fts(
                        cur,
                        collection_id,
                        doc_id,
                        doc,
                        doc_rowid=doc_rowid,
                        existed=True,
                        fts_enabled=fts_enabled,
                    )

    def _rows(
        self,
        cur,
        *,
        where=None,
        where_document=None,
        limit=None,
        offset=None,
        spec: Optional[_IncludeSpec] = None,
    ) -> list[dict]:
        validate_where(where)
        validate_where(where_document)
        spec = spec or _IncludeSpec.resolve(None, default_distances=False)
        collection_id = self._collection_id(cur)
        push = _get_where_sql(
            where,
            collection_id=collection_id,
            locus_columns=self._handle.has_locus_columns,
        )
        python_where = where is not None and push is None
        need_doc = spec.documents or bool(where_document)
        need_meta = spec.metadatas or python_where or need_doc
        need_emb = spec.embeddings
        cols = ["id"]
        if need_doc:
            cols.append("document")
        if need_meta:
            cols.append("metadata_json")
        if need_emb:
            cols.append("embedding")
        sql = f"SELECT {', '.join(cols)}\nFROM documents\nWHERE collection_id = ?"
        params: list = [collection_id]
        if push is not None and where:
            extra_sql, extra_params = push
            sql += " AND " + extra_sql
            params.extend(extra_params)
            # ``rowid + 0`` prevents SQLite's optimizer from abandoning the locus /
            # source_file index in favor of an ordered full-collection scan on
            # ``idx_documents_collection`` when ``LIMIT`` is present.
            sql += "\nORDER BY rowid + 0"
        else:
            sql += "\nORDER BY rowid"
        # Equality where is applied in SQL, so LIMIT/OFFSET are safe there too.
        # Python-side filters still have to scan, then slice.
        can_limit = (not python_where) and not where_document
        if can_limit and (limit is not None or offset):
            if limit is not None:
                sql += "\nLIMIT ?"
                params.append(int(limit))
            elif offset:
                sql += "\nLIMIT -1"
            if offset:
                sql += "\nOFFSET ?"
                params.append(int(offset))
        raw = cur.execute(sql, params).fetchall()
        out = []
        for row in raw:
            idx = 1
            doc = ""
            meta: dict = {}
            emb_blob = None
            if need_doc:
                doc = row[idx] or ""
                idx += 1
            if need_meta:
                doc, meta = decode_record(doc, _json_loads(row[idx]))
                idx += 1
            if need_emb:
                emb_blob = row[idx]
            if python_where and not matches_where(meta, where):
                continue
            if where_document and not matches_where_document(doc, where_document):
                continue
            out.append(
                {
                    "id": row[0],
                    "document": doc,
                    "metadata": meta,
                    "embedding": emb_blob,
                }
            )
        return out

    def _rows_by_ids(self, cur, collection_id: int, ids: list[str], spec: _IncludeSpec) -> dict:
        """Fetch requested columns for ``ids`` via ``IN``, keyed by id."""
        unique = []
        seen = set()
        for doc_id in ids:
            if doc_id not in seen:
                seen.add(doc_id)
                unique.append(doc_id)
        if not unique:
            return {}
        need_meta = spec.documents or spec.metadatas
        cols = ["id"]
        if spec.documents:
            cols.append("document")
        if need_meta:
            cols.append("metadata_json")
        if spec.embeddings:
            cols.append("embedding")
        by_id: dict = {}
        for start in range(0, len(unique), 900):
            chunk = unique[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            for row in cur.execute(
                f"SELECT {', '.join(cols)} FROM documents "
                f"WHERE collection_id = ? AND id IN ({placeholders})",
                (collection_id, *chunk),
            ):
                idx = 1
                doc = ""
                meta: dict = {}
                emb_blob = None
                if spec.documents:
                    doc = row[idx] or ""
                    idx += 1
                if need_meta:
                    doc, meta = decode_record(doc, _json_loads(row[idx]))
                    idx += 1
                if spec.embeddings:
                    emb_blob = row[idx]
                by_id[row[0]] = {
                    "id": row[0],
                    "document": doc,
                    "metadata": meta,
                    "embedding": emb_blob,
                }
        return by_id

    def _index_version(self, cur):
        if self._handle.immutable:
            db_file = os.path.join(self._handle.palace_path, _DB_FILENAME)
            # Immutable SQLite connections do not observe peer commits at all.
            # Reject an obsolete snapshot instead of combining it with a fresh
            # query; the next attempt reopens through the backend.
            try:
                wal_has_frames = os.path.getsize(db_file + "-wal") > 0
            except FileNotFoundError:
                wal_has_frames = False
            # SQLite's native read-only opener may leave empty sidecars. They
            # contain no newer data; nonempty WALs or main-file changes do.
            if (
                self._backend._database_signature(db_file) != self._handle.immutable_signature
                or wal_has_frames
            ):
                raise _SnapshotChanged()
        return (
            self._handle.conn,
            int(cur.execute("PRAGMA data_version").fetchone()[0]),
            self._handle.conn.total_changes,
        )

    def query(self, **kwargs) -> QueryResult:
        for _ in range(3):
            try:
                return self._query_once(**kwargs)
            except _SnapshotChanged:
                with self._handle.lock:
                    self._handle._native_cache.pop(self._collection_name, None)
                    # A live handle's stamp already tells the retry what changed.
                    if self._handle.immutable:
                        self._handle._vector_cache.clear()
        raise BackendError("Palace changed repeatedly during exact search; retry the query")

    def _query_once(
        self,
        *,
        query_texts=None,
        query_embeddings=None,
        n_results=10,
        where=None,
        where_document=None,
        include=None,
    ) -> QueryResult:
        if query_texts is not None:
            raise ValueError(
                "sqlite_exact requires query_embeddings; use palace.get_collection wrapper"
            )
        if query_embeddings is None:
            raise ValueError("query requires query_embeddings")
        if not query_embeddings:
            raise ValueError("query input must be a non-empty list")

        spec = _IncludeSpec.resolve(include, default_distances=True)
        outer_ids: list[list[str]] = []
        outer_docs: list[list[str]] = []
        outer_metas: list[list[dict]] = []
        outer_dists: list[list[float]] = []
        outer_embeds: list[list[list[float]]] = []
        n_results = max(0, int(n_results))

        with self._cursor() as cur:
            snapshot = self._index_version(cur)
            collection_id = self._collection_id(cur)
            expected_dim = self._collection_dimension(cur, collection_id)

            ids, mat, norms, scale = self._rank_vectors(
                cur, collection_id, where=where, where_document=where_document
            )

            for query_vector in query_embeddings:
                q = _as_vector_array(query_vector)
                if expected_dim is not None and int(q.size) != expected_dim:
                    raise DimensionMismatchError(
                        f"sqlite_exact collection {self._collection_name!r} expects "
                        f"embedding dimension {expected_dim}, got {int(q.size)}"
                    )
                if mat.size == 0 or n_results == 0:
                    outer_ids.append([])
                    outer_docs.append([])
                    outer_metas.append([])
                    outer_dists.append([])
                    if spec.embeddings:
                        outer_embeds.append([])
                    continue
                if mat.shape[1] != q.size:
                    raise DimensionMismatchError(
                        f"sqlite_exact collection {self._collection_name!r} expects "
                        f"embedding dimension {int(mat.shape[1])}, got {int(q.size)}"
                    )
                if scale is None:
                    rows, vecs = None, mat
                    dist = _cosine_distances(mat, q, norms)
                else:
                    rows, vecs = self._rerank_candidates(
                        cur, collection_id, ids, mat, norms, scale, q, n_results
                    )
                    dist = _cosine_distances(vecs, q)
                k = min(n_results, int(dist.size))
                if k < int(dist.size):
                    # Preserve the old stable row-order tie break, including
                    # ties at the cutoff; argpartition alone selects arbitrary ties.
                    cutoff = np.partition(dist, k - 1)[k - 1]
                    below = np.flatnonzero(dist < cutoff)
                    tied = np.flatnonzero(dist == cutoff)[: k - len(below)]
                    selected = np.concatenate((below, tied))
                    order = selected[np.argsort(dist[selected], kind="mergesort")]
                else:
                    order = np.argsort(dist, kind="mergesort")
                picked = order if rows is None else rows[order]
                top_ids = [ids[int(i)] for i in picked]
                docs_by_id: dict[str, str] = {}
                metas_by_id: dict[str, dict] = {}
                if spec.documents or spec.metadatas:
                    docs_by_id, metas_by_id = self._hydrate(cur, collection_id, top_ids, spec)
                outer_ids.append(top_ids)
                outer_docs.append(
                    [docs_by_id.get(doc_id, "") for doc_id in top_ids] if spec.documents else []
                )
                outer_metas.append(
                    [metas_by_id.get(doc_id, {}) for doc_id in top_ids] if spec.metadatas else []
                )
                outer_dists.append([float(dist[i]) for i in order] if spec.distances else [])
                if spec.embeddings:
                    outer_embeds.append([vecs[int(i)].astype(float).tolist() for i in order])

            if snapshot != self._index_version(cur):
                raise _SnapshotChanged()

        return QueryResult(
            ids=outer_ids,
            documents=outer_docs,
            metadatas=outer_metas,
            distances=outer_dists,
            embeddings=outer_embeds if spec.embeddings else None,
        )

    def _rank_vectors(
        self,
        cur,
        collection_id: int,
        *,
        where,
        where_document,
    ) -> tuple[list[str], np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Load (ids, embedding matrix, norms, int8 scale or None) for cosine ranking.

        The full embedding matrix and precomputed norms are cached on the
        handle after the first scan so later searches — filtered or not —
        do not re-read blobs or recompute vector norms.
        Equality filters then restrict by id; other filters fall back to
        ``_rows`` only to decide membership.
        """
        validate_where(where)
        validate_where(where_document)
        expected = self._collection_dimension(cur, collection_id)
        empty = np.zeros((0, expected or 0), dtype=np.float32)
        empty_norms = np.zeros((0,), dtype=np.float32)
        self._sync_vector_cache(cur)
        cached = self._handle._vector_cache.get(collection_id)
        if cached is None:
            cached = self._load_cache_entry(cur, collection_id, expected)
            self._handle._vector_cache[collection_id] = cached
            self._handle._vector_cache_names[collection_id] = self._collection_name
            if self._backend is not None:
                self._backend._start_vector_warmer()
        state = self._handle._snapshots.get(self._collection_name)
        position = self._handle._cache_seq.get(collection_id)
        if (
            state is not None
            and position is not None
            and position - state.seq >= _snapshot.REBASE_ENTRIES
        ):
            # The log grew long: fold it into a new base so a restart replays little. The cache was synced at the
            # top of this call; only save if nothing committed since.
            root = _snapshot.snapshot_root()
            if root and self._vector_stamp(cur) == self._handle._vector_stamp:
                cached = self._snapshot_save(cur, collection_id, cached, root, position)
                self._handle._vector_cache[collection_id] = cached
        ids, mat, norms, metas, scale = cached
        if not where and not where_document:
            return ids, mat, norms, scale
        if mat.size == 0:
            return ids, mat, norms, scale
        if where_document or not _where_uses_only_cached_keys(where):
            wanted = {
                row["id"] for row in self._rows(cur, where=where, where_document=where_document)
            }
            keep = [i for i, doc_id in enumerate(ids) if doc_id in wanted]
        else:
            keep = [i for i, meta in enumerate(metas) if matches_where(meta, where)]
        if not keep:
            return (
                [],
                empty if mat.size == 0 else np.zeros((0, mat.shape[1]), dtype=mat.dtype),
                empty_norms,
                scale,
            )
        idx = np.array(keep, dtype=np.intp)
        return [ids[i] for i in keep], mat[idx], norms[idx], scale

    def _rerank_candidates(self, cur, collection_id, ids, mat, norms, scale, q, n_results):
        """Best rows by the int8 matrix, with their float32 vectors read from SQLite.

        Returns (cache row indices in row order, float32 matrix of those rows);
        rows gone from the database since the cache was synced are dropped.
        """
        approx = _approx_cosine_distances(mat, q, norms, scale)
        take = min(int(approx.size), max(_RERANK_MIN, 2 * n_results))
        if take < approx.size:
            rows = np.sort(np.argpartition(approx, take - 1)[:take])
        else:
            rows = np.arange(approx.size)
        wanted = [ids[int(i)] for i in rows]
        exact: dict[str, np.ndarray] = {}
        for start in range(0, len(wanted), 900):
            chunk = wanted[start : start + 900]
            marks = ",".join("?" for _ in chunk)
            for doc_id, blob in cur.execute(
                f"SELECT id, embedding FROM documents WHERE collection_id = ? AND id IN ({marks})",
                (collection_id, *chunk),
            ):
                vec = _decode_array(blob)
                if vec is not None and vec.size == mat.shape[1]:
                    exact[doc_id] = vec
        rows = np.array([i for i in rows.tolist() if ids[i] in exact], dtype=np.intp)
        vecs = np.empty((len(rows), mat.shape[1]), dtype=np.float32)
        for j, i in enumerate(rows.tolist()):
            vecs[j] = exact[ids[i]]
        return rows, vecs

    def _vector_stamp(self, cur) -> tuple[int, Optional[int]]:
        """(data_version, write_generation); generation is None if it would not hold still."""
        for _ in range(3):
            first = cur.execute(_WRITE_GENERATION_SQL, (_WRITE_GENERATION_KEY,)).fetchone()
            data_version = int(cur.execute("PRAGMA data_version").fetchone()[0])
            second = cur.execute(_WRITE_GENERATION_SQL, (_WRITE_GENERATION_KEY,)).fetchone()
            if first == second:
                return data_version, int(first[0]) if first else None
        return data_version, None

    def _sync_vector_cache(self, cur) -> None:
        """Bring the cached matrices up to the database, patching when we can.

        Commits this process made are journaled with the ids they touched, so a
        search after one re-reads only those rows. Any other change (another
        process, a write that did not say which ids, a gap in the journal) drops
        the cache and the next load is a full read, as before.
        """
        handle = self._handle
        stamp = self._vector_stamp(cur)
        old = handle._vector_stamp
        if stamp == old:
            return
        handle._vector_stamp = stamp
        if old is None or not handle._vector_cache:
            handle._vector_cache.clear()
            handle._cache_seq.clear()
            return
        log = None
        if handle._cache_seq:
            # Snapshot mode: the database logs every write; read the position BEFORE patching so nothing is missed.
            log = self._log_position(cur)
            if log is None or log[1] != handle._log_epoch:
                handle._vector_cache.clear()  # triggers dropped/changed: writes may be unlogged
                handle._cache_seq.clear()
                return
        changed = None
        if stamp[1] is not None and old[1] is not None and stamp[1] > old[1]:
            changed = self._backend and self._backend._journal_since(
                handle.palace_path, old[1], stamp[1]
            )
        if changed is not None and sum(len(ids) for _, ids in changed) > _VECTOR_DELTA_MAX:
            changed = None
        if changed is None and log is None:
            handle._vector_cache.clear()
            return
        for collection_id in list(handle._vector_cache):
            name = handle._vector_cache_names.get(collection_id)
            try:
                if changed is not None:
                    ids = {i for coll, batch in changed if coll == name for i in batch}
                else:
                    ids = _snapshot.changes_since(
                        cur, handle._cache_seq.get(collection_id, log[0] + 1), log[0], collection_id
                    )
                patched = ids is not None and (
                    not ids or self._apply_vector_delta(cur, collection_id, ids)
                )
            except Exception:
                logger.debug("sqlite_exact vector patch failed; reloading", exc_info=True)
                patched = False
            if patched:
                if log is not None:
                    handle._cache_seq[collection_id] = log[0]
            else:
                handle._vector_cache.pop(collection_id, None)
                handle._cache_seq.pop(collection_id, None)

    def _apply_vector_delta(
        self, cur, collection_id: int, changed: set[str], strict_peak: bool = False
    ) -> bool:
        """Re-read ``changed`` rows and patch the cached matrix in place.

        False = drop the cache (full reload). The matrix is ~1 GB, so nothing
        here copies it unless the headroom left by the last load is used up.
        Callers hold the handle lock, so no search is reading the arrays.
        """
        ids, mat, norms, metas, scale = self._handle._vector_cache[collection_id]
        if scale is not None:
            mat, norms = _writable(mat, norms)
        expected = self._collection_dimension(cur, collection_id)
        ids_new, mat_new, norms_new, metas_new = self._load_all_vectors(
            cur, collection_id, expected, only_ids=sorted(changed)
        )
        if mat.size and mat_new.size and mat.shape[1] != mat_new.shape[1]:
            return False
        position = {doc_id: i for i, doc_id in enumerate(ids)}
        peak = self._handle._cache_peak.get(collection_id)
        if scale is not None and peak is not None and self._handle._scale_exact.get(collection_id):
            moved = bool(mat_new.size and (np.abs(mat_new) > peak).any())
            if not moved:
                old_rows = [position[d] for d in changed if d in position]
                moved = bool(
                    old_rows and int(np.abs(mat[old_rows].astype(np.int16)).max()) >= _PEAK_HOLDER_Q
                )
            if moved:
                if strict_peak:
                    return False  # a fresh load would derive a different scale: do the full load instead
                self._handle._scale_exact[collection_id] = False
        if scale is not None:
            mat_new, fits = _quantize(mat_new, scale)
            if not fits:  # a clipped row would rank wrongly; reload with a new scale
                return False
        found = set(ids_new)
        # Gone rows (also rows whose vector no longer fits): the last row moves into the
        # hole, so nothing is copied; row order only breaks ties between equal scores.
        for doc_id in [d for d in changed if d in position and d not in found]:
            i, last = position.pop(doc_id), len(ids) - 1
            if i != last:
                ids[i], metas[i] = ids[last], metas[last]
                mat[i], norms[i] = mat[last], norms[last]
                position[ids[i]] = i
            ids.pop()
            metas.pop()
            mat, norms = mat[:last], norms[:last]
        add = [j for j, doc_id in enumerate(ids_new) if doc_id not in position]
        n = len(ids)
        if add:
            mat, norms = _grow_rows(mat, norms, len(add), mat_new.shape[1])
        for j, doc_id in enumerate(ids_new):
            i = position.get(doc_id)
            if i is not None:
                mat[i], norms[i], metas[i] = mat_new[j], norms_new[j], metas_new[j]
        for offset, j in enumerate(add):
            mat[n + offset], norms[n + offset] = mat_new[j], norms_new[j]
            ids.append(ids_new[j])
            metas.append(metas_new[j])
        self._handle._vector_cache[collection_id] = (ids, mat, norms, metas, scale)
        return True

    def _snapshot_triggers(self, handle) -> str:
        return _ensure_snapshot_triggers(handle)

    def _log_position(self, cur) -> Optional[tuple[int, Optional[str]]]:
        """(change-log counter, epoch) if the triggers are intact, else None."""
        if _snapshot.triggers_state(self._handle.conn) != "ok":
            return None
        return _snapshot.current_seq(cur), _snapshot.read_epoch(cur)

    def _snapshot_load(
        self, cur, collection_id: int, expected: Optional[int], root: str, seq_now: int, epoch
    ):
        """The cache entry from the on-disk snapshot, brought up to date from the change log, or None."""
        handle = self._handle

        def install(entry):
            if entry is not None:
                handle._vector_cache[collection_id] = entry
                return entry
            return handle._vector_cache.pop(collection_id)

        got = _snapshot.try_load(
            root,
            handle.palace_path,
            self._collection_name,
            cur,
            collection_id,
            expected,
            seq_now,
            epoch,
            lambda changed: self._apply_vector_delta(
                cur, collection_id, set(changed), strict_peak=True
            ),
            install,
            lambda peak: (
                handle._cache_peak.__setitem__(collection_id, peak),
                handle._scale_exact.__setitem__(collection_id, True),
            ),
        )
        if got is None:
            handle._scale_exact.pop(collection_id, None)
            handle._cache_peak.pop(collection_id, None)
        handle._vector_cache.pop(collection_id, None)  # the caller installs the entry
        if got is None:
            return None
        entry, state = got
        handle._snapshots[self._collection_name] = state
        return entry

    def _snapshot_save(self, cur, collection_id: int, entry, root: str, seq: int):
        """Write ``entry`` as the new base snapshot (current to ``seq``) and map it; returns the entry to use."""
        try:
            peak = self._handle._cache_peak.get(collection_id)
            if peak is None or not self._handle._scale_exact.get(collection_id):
                return entry  # the cache's scale is no longer what a fresh load would use: do not persist it
            count = int(
                cur.execute(
                    "SELECT COUNT(*) FROM documents WHERE collection_id = ?", (collection_id,)
                ).fetchone()[0]
            )
            saved = _snapshot.save(
                root,
                self._handle.palace_path,
                self._collection_name,
                entry,
                seq,
                count,
                peak,
                self._handle._log_epoch,
            )
            if saved is None:
                return entry
            state, header = saved
            self._handle._snapshots[self._collection_name] = state
            ids, _mat, _norms, metas, scale = entry
            mat, norms = _snapshot.map_arrays(state.directory, header)
            if not self._handle.read_only:
                try:
                    _snapshot.truncate_log(self._handle.conn, seq)
                except sqlite3.Error:
                    logger.debug("sqlite_exact change log not truncated", exc_info=True)
            return ids, mat, norms, metas, scale
        except Exception:
            logger.warning("sqlite_exact snapshot not written", exc_info=True)
            return entry

    def _load_cache_entry(self, cur, collection_id: int, expected: Optional[int]):
        """Vector cache entry: from the snapshot when it is enabled and provably current, else a full load."""
        handle = self._handle
        root = _snapshot.snapshot_root() if _int8_cache_enabled() else None
        seq_before = None
        if root:
            trig = self._snapshot_triggers(handle)
            if trig != "unavailable":
                position = self._log_position(cur)
                if position is not None:
                    seq_before, handle._log_epoch = position
                    if trig == "ok":
                        entry = self._snapshot_load(
                            cur, collection_id, expected, root, seq_before, handle._log_epoch
                        )
                        if entry is not None:
                            handle._cache_seq[collection_id] = seq_before
                            return entry
        entry = self._load_cache_entry_full(cur, collection_id, expected)
        if seq_before is not None:
            # The load saw everything committed up to now; changes logged after seq_before are replayed on top
            # (idempotent: a replay re-reads the row), so a commit during the load does no harm.
            handle._cache_seq[collection_id] = seq_before
            if entry[4] is not None:
                entry = self._snapshot_save(cur, collection_id, entry, root, seq_before)
        return entry

    def _load_cache_entry_full(self, cur, collection_id: int, expected: Optional[int]):
        """Full load for the vector cache: int8 + per-dimension scale unless fp32 is asked for."""
        ids, mat, norms, metas = self._load_all_vectors(cur, collection_id, expected)
        if not _int8_cache_enabled() or mat.size == 0:
            return ids, mat, norms, metas, None
        peak = _int8_peak(mat)
        scale = _scale_from_peak(peak)
        self._handle._cache_peak[collection_id] = peak
        self._handle._scale_exact[collection_id] = True
        # Same spare rows as the float32 load, so own-write patches append in place.
        packed = np.empty((len(ids) + _VECTOR_HEADROOM, mat.shape[1]), dtype=np.int8)
        for start in range(0, len(ids), _LOAD_CHUNK_ROWS):
            stop = min(len(ids), start + _LOAD_CHUNK_ROWS)
            packed[start:stop] = _quantize(mat[start:stop], scale)[0]
        del mat  # the float32 matrix is no longer needed; free it before mapping the int8 copy
        packed = _map_int8(packed)
        return ids, packed[: len(ids)], norms, metas, scale

    def _load_all_vectors(
        self,
        cur,
        collection_id: int,
        expected: Optional[int],
        only_ids: Optional[list[str]] = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray, list[dict]]:
        wing_expr = _json_field_sql("wing", locus_columns=self._handle.has_locus_columns)
        room_expr = _json_field_sql("room", locus_columns=self._handle.has_locus_columns)
        select = f"""
            SELECT id, embedding, {wing_expr}, {room_expr},
                   json_extract(metadata_json, '$.source_file')
            FROM documents
            WHERE collection_id = ?
            """
        # Stream into a preallocated matrix: never hold the full ``rows`` list and a
        # second ``vecs`` list next to the matrix (a transient ~3x the matrix size).
        if only_ids is None:
            total = cur.execute(
                "SELECT COUNT(*) FROM documents WHERE collection_id = ?", (collection_id,)
            ).fetchone()[0]
            # A full load leaves spare rows behind the matrix so later patches append
            # in place; see ``_grow_rows``.
            spare = _VECTOR_HEADROOM

            def batches():
                stream = cur.execute(select + "ORDER BY rowid", (collection_id,))
                while chunk := stream.fetchmany(_LOAD_CHUNK_ROWS):
                    yield chunk

        else:
            total, spare = len(only_ids), 0

            def batches():
                for start in range(0, len(only_ids), 900):
                    chunk = only_ids[start : start + 900]
                    marks = ",".join("?" for _ in chunk)
                    # No ORDER BY rowid: with it SQLite scans the whole collection (1.5 s hot)
                    # via idx_documents_collection instead of seeking the primary key.
                    yield cur.execute(
                        select + f"AND id IN ({marks})", (collection_id, *chunk)
                    ).fetchall()

        ids: list[str] = []
        metas: list[dict] = []
        # Rows with the same (wing, room, source_file) share one meta dict: a full load keeps
        # ~700k of them alive, and nothing edits one in place (a patch replaces the list slot).
        shared_metas: dict[tuple, dict] = {}
        buffer: Optional[np.ndarray] = None
        norm_buffer: Optional[np.ndarray] = None
        normed = 0
        for batch in batches():
            for doc_id, blob, wing, room, source_file in batch:
                vec = _decode_array(blob)
                if vec is None:
                    continue
                if expected is not None and vec.size != expected:
                    continue
                n = len(ids)
                if buffer is None:
                    buffer = np.empty((total + spare, vec.size), dtype=np.float32)
                    norm_buffer = np.empty(total + spare, dtype=np.float32)
                elif n == len(buffer):  # rows were added after COUNT(*)
                    buffer, norm_buffer = _grow_buffers(buffer, norm_buffer, n)
                if vec.size != buffer.shape[1]:
                    raise ValueError("all input arrays must have same shape")
                buffer[n] = vec
                ids.append(doc_id)
                key = (wing, room, source_file)
                meta = shared_metas.get(key) if only_ids is None else None
                if meta is None:
                    meta = {}
                    if wing is not None:
                        meta["wing"] = decode_value(wing)
                    if room is not None:
                        meta["room"] = decode_value(room)
                    if source_file is not None:
                        meta["source_file"] = decode_value(source_file)
                    if only_ids is None:
                        shared_metas[key] = meta
                metas.append(meta)
            if buffer is not None and len(ids) > normed:
                # Per chunk: a whole-matrix np.linalg.norm allocates a matrix-sized temporary.
                norm_buffer[normed : len(ids)] = np.linalg.norm(buffer[normed : len(ids)], axis=1)
                normed = len(ids)
        if buffer is None:
            return (
                ids,
                np.zeros((0, expected or 0), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                metas,
            )
        return ids, buffer[: len(ids)], norm_buffer[: len(ids)], metas

    def _hydrate(self, cur, collection_id: int, ids: list[str], spec) -> tuple[dict, dict]:
        docs: dict[str, str] = {}
        metas: dict[str, dict] = {}
        if not ids:
            return docs, metas
        doc_col = "document" if spec.documents else "NULL"
        for start in range(0, len(ids), 900):
            chunk = ids[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            for doc_id, doc, meta_json in cur.execute(
                f"SELECT id, {doc_col}, metadata_json FROM documents "
                f"WHERE collection_id = ? AND id IN ({placeholders})",
                (collection_id, *chunk),
            ):
                docs[doc_id], metas[doc_id] = decode_record(doc or "", _json_loads(meta_json))
        return docs, metas

    def get(
        self,
        *,
        ids=None,
        where=None,
        where_document=None,
        limit=None,
        offset=None,
        include=None,
    ) -> GetResult:
        spec = _IncludeSpec.resolve(include, default_distances=False)
        # get(ids=...) must not scan the collection: look up by primary key.
        if ids is not None:
            validate_where(where)
            validate_where(where_document)
            lookup_spec = _IncludeSpec(
                documents=spec.documents or bool(where_document),
                metadatas=spec.metadatas or bool(where),
                distances=False,
                embeddings=spec.embeddings,
            )
            with self._cursor() as cur:
                collection_id = self._collection_id(cur)
                by_id = self._rows_by_ids(cur, collection_id, list(ids), lookup_spec)
            rows = [
                by_id[doc_id]
                for doc_id in ids
                if doc_id in by_id
                and matches_where(by_id[doc_id]["metadata"], where)
                and matches_where_document(by_id[doc_id]["document"], where_document)
            ]
            if offset:
                rows = rows[offset:]
            if limit is not None:
                rows = rows[:limit]
            return self._get_result(rows, spec)

        # Unfiltered (or SQL-pushable equality) pages: LIMIT/OFFSET in SQL.
        # Negative bounds stay on the Python slice path — SQLite does not
        # honor a negative LIMIT/OFFSET the way a Python slice does.
        with self._cursor() as cur:
            push = _get_where_sql(
                where,
                collection_id=self._collection_id(cur),
                locus_columns=self._handle.has_locus_columns,
            )
            python_where = bool(where_document) or (where is not None and push is None)
            push_page = (
                not python_where
                and (limit is None or limit >= 0)
                and (offset is None or offset >= 0)
                and (limit is not None or offset)
            )
            if push_page:
                rows = self._rows(
                    cur,
                    where=where,
                    where_document=where_document,
                    limit=limit,
                    offset=offset,
                    spec=spec,
                )
            else:
                rows = self._rows(cur, where=where, where_document=where_document, spec=spec)
        if not push_page:
            if offset:
                rows = rows[offset:]
            if limit is not None:
                rows = rows[:limit]
        return self._get_result(rows, spec)

    def get_recent(self, *, limit, where=None, order_field="filed_at", include=None):
        """Newest ``limit`` records by the instant in ``order_field``, read in SQL.

        Text order is instant order only within one timestamp form, so the
        newest UTC-suffixed values and the newest of the rest are read
        separately and merged; records without the field follow in storage
        order. A filter SQL cannot evaluate keeps the base implementation.
        """
        if limit is None or limit <= 0:
            return super().get_recent(
                limit=limit, where=where, order_field=order_field, include=include
            )
        validate_where(where)
        push = _equality_where_sql(where, locus_columns=self._handle.has_locus_columns)
        if push is None or not _FACET_FIELD_RE.match(order_field):
            return super().get_recent(
                limit=limit, where=where, order_field=order_field, include=include
            )
        spec = _IncludeSpec.resolve(include, default_distances=False)
        filter_sql, filter_params = push
        # Spelled exactly like the recency indexes so the planner can use them.
        ts = _json_field_sql(order_field, locus_columns=False)
        dated = f"typeof({ts}) = 'text' AND {ts} > ''"
        utc = f"(substr({ts}, -6) = '+00:00' OR substr({ts}, -1) IN ('Z', 'z'))"
        with self._cursor() as cur:
            collection_id = self._collection_id(cur)
            # For a wing ``IN`` list the planner prefers walking the whole
            # filed_at index over reading each wing's newest from the wing one.
            scopes = [where or {}, *(where or {}).get("$and", [])]
            hint = ""
            if (
                order_field == "filed_at"
                and any("wing" in scope for scope in scopes)
                and self._handle.has_locus_columns
                and cur.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
                    (_WING_FILED_AT_INDEX,),
                ).fetchone()
            ):
                hint = f" INDEXED BY {_WING_FILED_AT_INDEX}"

            def read(condition, condition_params, order):
                return cur.execute(
                    f"SELECT id, {ts} FROM documents{hint}"
                    f" WHERE collection_id = ? AND ({filter_sql}) AND {condition}"
                    f" ORDER BY {order} LIMIT ?",
                    (collection_id, *filter_params, *condition_params, limit),
                ).fetchall()

            # The newest ``limit`` values in text order give a text floor that
            # bounds how far back either form reads.
            newest = read(dated, [], f"{ts} DESC")
            floor = recency_floor(r[1] for r in newest) if len(newest) == limit else ""
            rows = read(f"{dated} AND {ts} >= ? AND {utc}", [floor], f"{ts} DESC, id") + read(
                f"{dated} AND {ts} >= ? AND NOT {utc}", [floor], f"{ts} DESC, id"
            )
            rows.sort(key=lambda r: r[0])
            rows.sort(key=lambda r: recency_key(r[1]), reverse=True)
            ids = [r[0] for r in rows[:limit]]
            if len(ids) < limit:
                ids += [r[0] for r in read(f"NOT ({dated})", [], "rowid")][: limit - len(ids)]
            by_id = self._rows_by_ids(cur, collection_id, ids, spec)
        return self._get_result([by_id[i] for i in ids if i in by_id], spec)

    @staticmethod
    def _get_result(rows: list[dict], spec: _IncludeSpec) -> GetResult:
        return GetResult(
            ids=[row["id"] for row in rows],
            documents=[row["document"] for row in rows] if spec.documents else [],
            metadatas=[row["metadata"] for row in rows] if spec.metadatas else [],
            embeddings=(
                [_decode_vector(row["embedding"]) for row in rows] if spec.embeddings else None
            ),
        )

    def delete(self, *, ids=None, where=None):
        with self._cursor(write=True) as cur:
            collection_id = self._collection_id(cur)
            if ids is None:
                rows = self._rows(cur, where=where)
                ids = [row["id"] for row in rows]
            target_ids = list(ids or [])
            self._touch(target_ids)
            if not target_ids:
                return
            fts_enabled = self._fts_available(cur)
            rowids: list[int] = []
            for start in range(0, len(target_ids), 900):
                chunk = target_ids[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                found = cur.execute(
                    f"SELECT rowid FROM documents WHERE collection_id = ? AND id IN ({placeholders})",
                    (collection_id, *chunk),
                ).fetchall()
                rowids.extend(int(r[0]) for r in found)
            for start in range(0, len(rowids), 900):
                chunk = rowids[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                cur.execute(
                    f"DELETE FROM documents WHERE rowid IN ({placeholders})",
                    chunk,
                )
                if fts_enabled:
                    cur.execute(
                        f"DELETE FROM docs_fts WHERE rowid IN ({placeholders})",
                        chunk,
                    )

    def count(self) -> int:
        with self._cursor() as cur:
            collection_id = self._collection_id(cur)
            row = cur.execute(
                "SELECT COUNT(*) FROM documents WHERE collection_id = ?",
                (collection_id,),
            ).fetchone()
            return int(row[0]) if row else 0

    def iter_metadata(
        self,
        keys: Optional[Any] = None,
        *,
        require_key: Optional[str] = None,
        equals: Optional[dict] = None,
    ):
        """Stream every drawer's metadata from sqlite_exact in one linear pass.

        Matches :meth:`ChromaCollection.iter_metadata`:
        - With ``keys``, only those keys are returned, and a drawer that has
          none of them (or only ``None`` values) is skipped.
        - With ``keys=None``, every key is returned and a drawer without
          metadata yields ``None``.
        - ``require_key`` limits the scan to drawers holding a string value
          under that key.
        - ``equals`` limits the scan to drawers whose string value under each
          key equals the given one (pushed into SQL via locus/expression
          indexes when possible).
        """
        key_tuple = tuple(keys) if keys is not None else None
        equals_dict = dict(equals) if equals else None

        def rows():
            with self._cursor() as cur:
                collection_id = self._collection_id(cur)
                locus = self._handle.has_locus_columns
                clauses = ["collection_id = ?"]
                params: list[Any] = [collection_id]
                multi_key: Optional[str] = None
                multi_vals: Optional[list[str]] = None
                # True only when every ``equals`` entry is enforced in SQL, so
                # the source_file shortcut below may skip the Python recheck.
                fully_pushed = True
                if equals_dict:
                    for k, v in equals_dict.items():
                        if isinstance(v, (list, tuple, set, frozenset)) and not v:
                            return  # empty membership list matches nothing
                        if _FACET_FIELD_RE.match(k) and isinstance(v, str):
                            expr = _json_field_sql(k, locus_columns=locus)
                            clauses.append(f"{expr} = ?")
                            params.append(encode_filter(v))
                        elif (
                            _FACET_FIELD_RE.match(k)
                            and multi_key is None
                            and isinstance(v, (list, tuple, set, frozenset))
                            and all(isinstance(x, str) for x in v)
                        ):
                            multi_key = k
                            # De-duplicate so a value repeated across 900-item
                            # chunks cannot yield the same row twice.
                            multi_vals = list(dict.fromkeys(encode_filter(value) for value in v))
                        else:
                            fully_pushed = False
                if (
                    fully_pushed
                    and key_tuple == ("source_file",)
                    # The shortcut yields string paths only, which is exactly
                    # require_key="source_file"; otherwise non-string values
                    # must survive, so take the general path.
                    and require_key == "source_file"
                    and multi_key is None
                ):
                    sf_expr = _json_field_sql("source_file", locus_columns=locus)
                    clauses.append(f"{sf_expr} IS NOT NULL")
                    where_sql = " AND ".join(clauses)
                    for (sf,) in cur.execute(
                        f"SELECT {sf_expr} FROM documents WHERE {where_sql}", params
                    ):
                        if isinstance(sf, str):
                            yield {"source_file": decode_value(sf)}
                    return
                where_sql = " AND ".join(clauses)
                if multi_key is not None and multi_vals is not None:
                    m_expr = _json_field_sql(multi_key, locus_columns=locus)
                    chunks = (
                        multi_vals[start : start + 900] for start in range(0, len(multi_vals), 900)
                    )
                else:
                    chunks = (None,)
                for chunk in chunks:
                    sql = f"SELECT metadata_json FROM documents WHERE {where_sql}"
                    query_params = params
                    if chunk is not None:
                        ph = ",".join("?" for _ in chunk)
                        sql += f" AND {m_expr} IN ({ph})"
                        query_params = (*params, *chunk)
                    # Keep the cursor lazy: a metadata pass over a large palace
                    # must not retain every JSON document before yielding one.
                    for (raw,) in cur.execute(sql, query_params):
                        _, meta = decode_record("", _json_loads(raw))
                        if require_key is not None and not isinstance(meta.get(require_key), str):
                            continue
                        if equals_dict and not all(
                            isinstance(meta.get(k), str)
                            and (
                                meta.get(k) == v
                                if isinstance(v, str)
                                else isinstance(v, (list, tuple, set, frozenset))
                                and meta.get(k) in v
                            )
                            for k, v in equals_dict.items()
                        ):
                            continue
                        if key_tuple is not None:
                            # Keep explicit nulls so the mined-file prefetch can
                            # distinguish an absent key from a stored null.
                            projected = {k: meta[k] for k in key_tuple if k in meta}
                            if any(v is not None for v in projected.values()):
                                yield projected
                        else:
                            yield meta if meta else None

        return rows()

    def get_all_metadata(self, where: Optional[dict] = None) -> list[dict]:
        """Every matching drawer's metadata in one pass."""
        if where is None:
            rows = self.iter_metadata()
            if rows is not None:
                try:
                    return [m or {} for m in rows]
                except sqlite3.Error:
                    logger.debug("sqlite_exact metadata scan failed; paging instead", exc_info=True)
        return super().get_all_metadata(where=where)

    def facet_counts(
        self,
        field: str,
        where: Optional[dict] = None,
        limit: int = 1000,
    ) -> dict[str, int]:
        validate_where(where)
        if not _FACET_FIELD_RE.match(field):
            raise UnsupportedCapabilityError(f"facet field {field!r} is not a JSON key")
        push = _equality_where_sql(where, locus_columns=self._handle.has_locus_columns)
        if push is None:
            raise UnsupportedCapabilityError("facet_counts does not support local-only filters")
        extra_sql, params = push
        with self._cursor() as cur:
            collection_id = self._collection_id(cur)
            expr = _json_field_sql(field, locus_columns=self._handle.has_locus_columns)
            rows = cur.execute(
                f"""
                SELECT {expr} AS k, COUNT(*)
                FROM documents
                WHERE collection_id = ?
                  AND {expr} IS NOT NULL
                  AND ({extra_sql})
                GROUP BY 1
                ORDER BY 2 DESC, 1
                LIMIT ?
                """,
                (collection_id, *params, int(limit)),
            ).fetchall()
        return {str(decode_value(key)): int(count) for key, count in rows if key is not None}

    def lexical_search(self, *, query: str, n_results: int = 10, where: Optional[dict] = None):
        validate_where(where)
        with self._cursor() as cur:
            hits = self._lexical_search_fts(cur, query=query, n_results=n_results, where=where)
            if hits is not None:
                return LexicalResult(hits=hits)
            rows = self._rows(cur, where=where)
        scores = bm25_scores(query, [row["document"] for row in rows])
        scored = [
            LexicalHit(
                id=row["id"],
                document=row["document"],
                metadata=row["metadata"],
                score=score,
            )
            for row, score in zip(rows, scores)
            if score > 0
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return LexicalResult(hits=scored[:n_results])

    def _lexical_search_fts(self, cur, *, query: str, n_results: int, where: Optional[dict]):
        if not self._fts_available(cur):
            return None
        collection_id = self._collection_id(cur)
        # docs_fts is shared by every collection, so a match on a common word walks the
        # posting lists of all ~340k drawers even when the collection asked for is the
        # ~1.4k closets (5-8 s cold). Small collections are cheaper to scan directly.
        small = cur.execute(
            "SELECT COUNT(*) FROM (SELECT 1 FROM documents WHERE collection_id = ? LIMIT ?)",
            (collection_id, _FTS_MIN_ROWS),
        ).fetchone()[0]
        if small < _FTS_MIN_ROWS:
            return None
        tokens = [t for t in tokenize(query) if len(t) >= 2]
        tokens = [t for t in tokens if t not in FTS_STOP_WORDS] or tokens
        if not tokens:
            return None
        fts_query = " OR ".join(tokens)
        try:
            limit_sql = "" if where else "LIMIT ?"
            params = (fts_query, collection_id)
            if not where:
                params = (*params, max(n_results * 5, n_results))
            rows = cur.execute(
                f"""
                SELECT doc_id, bm25(docs_fts) AS rank
                FROM docs_fts
                WHERE docs_fts MATCH ? AND collection_id = ?
                ORDER BY rank
                {limit_sql}
                """,
                params,
            ).fetchall()
        except sqlite3.Error:
            logger.debug("sqlite_exact FTS query failed; using Python lexical scan", exc_info=True)
            return None
        if not rows:
            return []
        ids = [row[0] for row in rows]
        docs = []
        for start in range(0, len(ids), 900):
            chunk_ids = ids[start : start + 900]
            placeholders = ",".join("?" for _ in chunk_ids)
            docs.extend(
                cur.execute(
                    f"""
                    SELECT id, document, metadata_json
                    FROM documents
                    WHERE collection_id = ? AND id IN ({placeholders})
                    """,
                    (collection_id, *chunk_ids),
                ).fetchall()
            )
        by_id = {
            doc_id: decode_record(doc or "", _json_loads(meta_json))
            for doc_id, doc, meta_json in docs
        }
        hits = []
        for doc_id, rank in rows:
            doc_meta = by_id.get(doc_id)
            if doc_meta is None:
                continue
            doc, meta = doc_meta
            if not matches_where(meta, where):
                continue
            hits.append(
                LexicalHit(
                    id=doc_id,
                    document=doc,
                    metadata=meta,
                    score=-float(rank),
                )
            )
            if len(hits) >= n_results:
                break
        return hits

    def close(self) -> None:
        self._closed = True

    def health(self) -> HealthStatus:
        if self._closed or self._handle.closed:
            return HealthStatus.unhealthy("collection closed")
        return HealthStatus.healthy()

    def maintenance_state(self) -> dict:
        try:
            rows = self.count()
        except Exception:
            rows = 0
        # vector_index is null by design — exact cosine over every row, no ANN.
        state = {"row_count": rows, "vector_index": None}
        try:
            with self._cursor() as cur:
                page_count = cur.execute("PRAGMA page_count").fetchone()
                freelist = cur.execute("PRAGMA freelist_count").fetchone()
                data_version = cur.execute("PRAGMA data_version").fetchone()
            state["page_count"] = int(page_count[0]) if page_count else 0
            state["freelist_pages"] = int(freelist[0]) if freelist else 0
            db_path = SQLiteExactBackend._db_path(self._handle.palace_path)
            file_token = []
            for suffix in ("", "-wal"):
                path = f"{db_path}{suffix}"
                try:
                    stat = os.stat(path)
                    file_token.append([suffix or "db", stat.st_size, stat.st_mtime_ns])
                except FileNotFoundError:
                    file_token.append([suffix or "db", None, None])
            state["consistency_token"] = {
                "data_version": int(data_version[0]) if data_version else 0,
                "files": file_token,
            }
        except Exception:
            pass
        return state

    def run_maintenance(self, kind: str):
        from .base import MaintenanceResult, UnsupportedMaintenanceKindError

        if kind not in SQLiteExactBackend.maintenance_kinds:
            raise UnsupportedMaintenanceKindError(
                f"sqlite_exact does not support maintenance kind {kind!r}"
            )
        if kind == "analyze":
            # Refresh planner stats. Concurrent runs serialize on the handle lock.
            with self._cursor(write=True) as cur:
                self._touch(())
                cur.execute("ANALYZE")
            return MaintenanceResult(kind="analyze", status="ran")

        # compact → VACUUM. It cannot run inside a transaction, so flip the
        # connection to autocommit for the duration. _write_lock takes the
        # handle mutex before the palace lease so a waiting thread cannot
        # retain stale process-reentrant ownership after another thread exits.
        before = self.maintenance_state()
        with self._write_lock():
            conn = self._handle.conn
            prev_isolation = conn.isolation_level
            try:
                conn.commit()
                conn.isolation_level = None
                conn.execute("VACUUM")
            finally:
                conn.isolation_level = prev_isolation
        after = self.maintenance_state()
        reclaimed = max(0, before.get("page_count", 0) - after.get("page_count", 0))
        return MaintenanceResult(
            kind="compact",
            status="ran",
            stats={
                "pages_before": before.get("page_count", 0),
                "pages_after": after.get("page_count", 0),
                "pages_reclaimed": reclaimed,
            },
        )


class SQLiteExactBackend(BaseBackend):
    name = "sqlite_exact"
    capabilities = frozenset(
        {
            "requires_explicit_embeddings",
            "supports_embeddings_in",
            "supports_embeddings_passthrough",
            "supports_embeddings_out",
            "supports_metadata_filters",
            "supports_metadata_facets",
            "supports_lexical_search",
            "local_mode",
        }
    )
    # "reindex" is intentionally omitted: sqlite_exact does exact cosine over
    # every row (no ANN index to build), so it has no analogue for it.
    maintenance_kinds = frozenset({"analyze", "compact"})

    def __init__(self):
        self._clients: dict[str, _SQLiteExactHandle] = {}
        self._read_only_clients: dict[str, _SQLiteExactHandle] = {}
        self._palace_lifetimes: dict[str, object] = {}
        self._clients_lock = threading.RLock()
        self._closed = False
        self._warmer_started = False
        # palace -> {write_generation: (collection name, touched ids | None)} for
        # commits made by this process; lets a reader patch instead of reload.
        self._journal: dict[str, dict[int, tuple[str, Optional[frozenset[str]]]]] = {}
        self._journal_lock = threading.Lock()

    @staticmethod
    def _journal_key(palace_path: str) -> str:
        return os.path.normcase(os.path.abspath(palace_path))

    def _journal_add(
        self, palace_path: str, generation: int, collection: str, ids: Optional[set[str]]
    ) -> None:
        with self._journal_lock:
            entries = self._journal.setdefault(self._journal_key(palace_path), {})
            entries[generation] = (collection, None if ids is None else frozenset(ids))
            if len(entries) > 2 * _VECTOR_JOURNAL_KEEP:
                for old in sorted(entries)[:-_VECTOR_JOURNAL_KEEP]:
                    del entries[old]

    def _journal_discard(self, palace_path: str, generation: int) -> None:
        with self._journal_lock:
            self._journal.get(self._journal_key(palace_path), {}).pop(generation, None)

    def _journal_since(self, palace_path: str, after: int, upto: int):
        """[(collection, ids)] for generations after+1..upto, or None if any is unknown."""
        with self._journal_lock:
            entries = self._journal.get(self._journal_key(palace_path), {})
            found = [entries.get(gen) for gen in range(after + 1, upto + 1)]
        if any(entry is None or entry[1] is None for entry in found):
            return None
        return found

    def _start_vector_warmer(self) -> None:
        with self._clients_lock:
            if self._warmer_started or self._closed:
                return
            self._warmer_started = True
        threading.Thread(
            target=self._warm_vector_caches_loop, daemon=True, name="sqlite-exact-warm"
        ).start()

    def _warm_vector_caches_loop(self) -> None:
        # shortcut: polls every 2 s and patches (own commits) or reloads (anyone else's) the cached vector matrix right after a commit, so a search does not pay for it; a full reload that starts with cold file cache still takes 20-30 s.
        while not self._closed:
            time.sleep(2)
            try:
                self._refresh_vector_caches()
            except Exception:
                logger.debug("sqlite_exact vector warmer pass failed", exc_info=True)

    def _refresh_vector_caches(self) -> None:
        with self._clients_lock:
            handles = list(self._clients.values()) + list(self._read_only_clients.values())
        for handle in handles:
            with handle.lock:
                if handle.closed or not handle._vector_cache_names:
                    continue
                cur = handle.conn.cursor()
                names = list(handle._vector_cache_names.items())
                SQLiteExactCollection(handle, names[0][1], self)._sync_vector_cache(cur)
                for collection_id, name in names:
                    if collection_id not in handle._vector_cache:
                        coll = SQLiteExactCollection(handle, name, self)
                        expected = coll._collection_dimension(cur, collection_id)
                        handle._vector_cache[collection_id] = coll._load_cache_entry(
                            cur, collection_id, expected
                        )

    @staticmethod
    def _db_path(palace_path: str) -> str:
        return os.path.join(palace_path, _DB_FILENAME)

    @staticmethod
    def _database_signature(db_path: str) -> tuple:
        """Detect completed writer/checkpoint cycles, even with unchanged size.

        Stat identity and times detect replacement and updates between
        checkpoints. The header pragmas cover page-1 changes. A leaf commit
        changes neither, and the filesystem clock can reuse ``st_mtime_ns``,
        so the header tuple ends with ``meta.write_generation``, advanced on
        each write transaction. Never return a cached snapshot after a failed
        filesystem read.

        The header is read through a throwaway ``immutable=1`` connection, not
        a plain ``open()``: closing a non-SQLite descriptor on the database
        drops every POSIX lock this process holds on it, including the SHARED
        lock a sibling writer keeps for the life of its WAL connection. See
        :mod:`mempalace.backends._magic`.
        """
        stat = os.stat(db_path)
        header = read_header_fields(
            db_path,
            extra=(_WRITE_GENERATION_SQL, (_WRITE_GENERATION_KEY,)),
        )
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, header)

    @staticmethod
    def _wal_sidecar_state(db_path: str) -> tuple[bool, bool]:
        return (
            os.path.isfile(f"{db_path}-wal"),
            os.path.isfile(f"{db_path}-shm"),
        )

    @staticmethod
    def _connect_read_only(db_path: str) -> tuple[sqlite3.Connection, bool]:
        """Open without creating WAL files while preserving an active WAL.

        Returns ``(connection, immutable)``. ``immutable`` is True when the
        database was clean (no WAL) and was opened with ``immutable=1``.
        """
        wal_exists, shm_exists = SQLiteExactBackend._wal_sidecar_state(db_path)
        if wal_exists != shm_exists:
            raise BackendError(
                "sqlite_exact read-only open found an incomplete WAL sidecar set; "
                "open the palace after its writer exits cleanly or restore both "
                "the -wal and -shm files"
            )

        db_uri = Path(db_path).resolve().as_uri()
        if wal_exists:
            # An active writer's uncheckpointed rows live in the WAL. With both
            # sidecars already present, mode=ro can read them without creating
            # filesystem state, including on a read-only mount.
            db_uri = f"{db_uri}?mode=ro"
            immutable = False
        else:
            # A clean WAL-mode database would otherwise make SQLite create new
            # -wal/-shm files while connecting. Immutable mode is safe here
            # only until a writer creates sidecars this connection would miss.
            db_uri = f"{db_uri}?mode=ro&immutable=1"
            immutable = True
        return sqlite3.connect(db_uri, uri=True, check_same_thread=False), immutable

    def _retire_read_only_handle(self, palace_path: str, handle: _SQLiteExactHandle) -> None:
        """Drop a cached read-only handle so the next open re-evaluates WAL state."""
        self._read_only_clients.pop(palace_path, None)
        with handle.lock:
            handle.retired = True
            if handle.closed:
                return
            handle.closed = True
            try:
                handle.conn.close()
            except Exception:
                logger.debug(
                    "Failed to close stale immutable sqlite_exact reader for %s",
                    palace_path,
                    exc_info=True,
                )

    def _connect(self, palace_path: str, create: bool, *, read_only: bool = False):
        if self._closed:
            raise BackendClosedError("SQLiteExactBackend has been closed")
        if create and read_only:
            raise ValueError("sqlite_exact read-only connections cannot create a palace")
        db_path = self._db_path(palace_path)
        if not create and not os.path.isfile(db_path):
            raise PalaceNotFoundError(db_path)
        if create:
            os.makedirs(palace_path, exist_ok=True)
            try:
                os.chmod(palace_path, 0o700)
            except (OSError, NotImplementedError):
                pass
        # Hold the registry lock across cache-check + connect + schema init:
        # two threads first-opening the same palace must not each create a
        # connection (the loser leaked unclosed and outlived close()) nor run
        # _init_schema concurrently on a fresh file, which surfaces transient
        # "database is locked" errors before WAL mode is established. Only
        # first-open pays for the I/O under the lock; cache hits are a dict
        # probe.
        with self._clients_lock:
            if self._closed:
                raise BackendClosedError("SQLiteExactBackend has been closed")
            clients = self._read_only_clients if read_only else self._clients
            cached = clients.get(palace_path)
            if cached is not None and not cached.closed:
                if read_only and cached.immutable:
                    # An immutable snapshot freezes the clean-database view.
                    # An active WAL or a completed writer/checkpoint cycle makes
                    # the immutable snapshot stale. A lone sidecar with an
                    # unchanged database remains a transient mid-open state.
                    wal_exists, shm_exists = self._wal_sidecar_state(db_path)
                    changed = self._database_signature(db_path) != cached.immutable_signature
                    try:
                        wal_has_data = wal_exists and os.path.getsize(db_path + "-wal") > 0
                    except FileNotFoundError:
                        wal_has_data = False
                    # Native read-only opens may leave empty sidecars. They
                    # contain no commit and must not evict the warm index.
                    if (wal_has_data and shm_exists) or changed:
                        self._retire_read_only_handle(palace_path, cached)
                        cached = None
                if cached is not None:
                    return cached
            if read_only:
                # Capture before opening/reading so a concurrent writer cannot
                # make an old snapshot appear to have the new file's signature.
                signature = self._database_signature(db_path)
                conn, immutable = self._connect_read_only(db_path)
            else:
                conn = sqlite3.connect(db_path, check_same_thread=False)
                immutable = False
            try:
                conn.row_factory = sqlite3.Row
                lock = threading.RLock()
                handle = _SQLiteExactHandle(
                    conn,
                    lock,
                    palace_path,
                    read_only=read_only,
                    immutable=immutable,
                )
                handle.immutable_signature = signature if immutable else None
                handle.lifetime = self._palace_lifetimes.setdefault(palace_path, object())
                with handle.lock:
                    if read_only:
                        # ``mode=ro`` prevents filesystem writes. ``query_only``
                        # adds a second connection-local guard so a future
                        # refactor cannot accidentally introduce a temp/schema
                        # write through a read-only MCP collection.
                        conn.execute("PRAGMA query_only=ON")
                    else:
                        from ..palace import mine_palace_lock

                        with mine_palace_lock(palace_path):
                            self._init_schema(conn)
                    handle.has_dimension_column = "dimension" in {
                        row[1] for row in conn.execute("PRAGMA table_info(collections)")
                    }
                    handle.has_locus_columns = _documents_has_locus_columns(conn)
                    if not read_only and _snapshot.snapshot_root():
                        _ensure_snapshot_triggers(handle)
            except BaseException:
                conn.close()
                raise
            clients[palace_path] = handle
            return handle

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                dimension INTEGER,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                collection_id INTEGER NOT NULL,
                id TEXT NOT NULL,
                document TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB NOT NULL,
                dim INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (collection_id, id),
                FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_documents_collection
                ON documents(collection_id);
            """
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(collections)").fetchall()}
        if "dimension" not in columns:
            conn.execute("ALTER TABLE collections ADD COLUMN dimension INTEGER")
        self._ensure_locus_columns(conn)
        for key in _PARENT_ID_KEYS:
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_documents_coll_{key} "
                f"ON documents(collection_id, json_extract(metadata_json, '$.{key}'))"
            )
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts
                USING fts5(collection_id UNINDEXED, doc_id UNINDEXED, document)
                """
            )
            conn.execute(
                """
                INSERT INTO meta(key, value)
                VALUES ('fts5_available', '1')
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """
            )
            self._ensure_fts_rowid_sync(conn)
        except sqlite3.OperationalError:
            conn.execute(
                """
                INSERT INTO meta(key, value)
                VALUES ('fts5_available', '0')
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """
            )
        conn.commit()

    @staticmethod
    def _ensure_fts_rowid_sync(conn: sqlite3.Connection) -> None:
        """Ensure ``docs_fts.rowid`` matches ``documents.rowid`` for O(log N) updates.

        Prior to v3.11.1, ``_replace_fts`` inserted into ``docs_fts`` without an
        explicit ``rowid`` and deleted by ``UNINDEXED`` ``(collection_id, doc_id)``
        columns, causing a full-table FTS5 scan on every write. Synchronizing
        ``docs_fts.rowid = documents.rowid`` allows ``DELETE FROM docs_fts WHERE
        rowid = ?`` to use the FTS5 B-tree primary key directly.
        """
        synced = conn.execute("SELECT value FROM meta WHERE key = 'fts5_rowid_synced'").fetchone()
        if synced is not None and synced[0] == "1":
            return
        doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        if doc_count > 0:
            fts_count = int(conn.execute("SELECT COUNT(*) FROM docs_fts").fetchone()[0])
            mismatch = doc_count != fts_count
            if not mismatch:
                mismatch_row = conn.execute(
                    """
                    SELECT 1
                    FROM documents d
                    LEFT JOIN docs_fts f ON f.rowid = d.rowid
                    WHERE f.rowid IS NULL
                       OR CAST(f.collection_id AS INTEGER) != d.collection_id
                       OR f.doc_id != d.id
                    LIMIT 1
                    """
                ).fetchone()
                mismatch = mismatch_row is not None
            if mismatch:
                conn.execute(
                    """
                    DELETE FROM docs_fts
                    WHERE rowid IN (
                        SELECT f.rowid
                        FROM docs_fts f
                        LEFT JOIN documents d ON d.rowid = f.rowid
                        WHERE d.rowid IS NULL
                           OR CAST(f.collection_id AS INTEGER) != d.collection_id
                           OR f.doc_id != d.id
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO docs_fts(rowid, collection_id, doc_id, document)
                    SELECT d.rowid, d.collection_id, d.id, d.document
                    FROM documents d
                    LEFT JOIN docs_fts f ON f.rowid = d.rowid
                    WHERE f.rowid IS NULL
                    """
                )
        conn.execute(
            """
            INSERT INTO meta(key, value)
            VALUES ('fts5_rowid_synced', '1')
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """
        )

    @staticmethod
    def _ensure_locus_columns(conn: sqlite3.Connection) -> None:
        """Add VIRTUAL wing/room/hall columns, the locus index, and source_file.

        VIRTUAL generated columns are metadata-only (no table rewrite), so a
        1.6 GB palace does not copy embedding blobs. CREATE INDEX walks
        metadata_json once and stores the loci. Existing palaces migrate
        here on the next writable open. The source_file expression index is
        the closet-enrichment lookup (``get(where={source_file})``); the
        filed_at ones serve ``get_recent``. A read-only open never creates
        them and reads without.
        """
        cols = _document_column_names(conn)
        for field in _LOCUS_FIELDS:
            if field in cols:
                continue
            try:
                conn.execute(
                    f"ALTER TABLE documents ADD COLUMN {field} TEXT "
                    f"GENERATED ALWAYS AS (json_extract(metadata_json, '$.{field}')) VIRTUAL"
                )
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {_LOCUS_INDEX}
                ON documents(collection_id, wing, room, hall)
            """
        )
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {_SOURCE_FILE_INDEX}
                ON documents(
                    collection_id,
                    (json_extract(metadata_json, '$.source_file'))
                )
            """
        )
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {_FILED_AT_INDEX}
                ON documents(collection_id, (json_extract(metadata_json, '$.filed_at')), id)
            """
        )
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {_WING_FILED_AT_INDEX}
                ON documents(collection_id, wing, (json_extract(metadata_json, '$.filed_at')), id)
            """
        )

    def get_collection(
        self,
        *args,
        **kwargs,
    ) -> SQLiteExactCollection:
        palace, collection_name, create, read_only = self._normalize_args(args, kwargs)
        self.require_namespace_support(palace)
        palace_path = palace.local_path
        if palace_path is None:
            raise PalaceNotFoundError("SQLiteExactBackend requires PalaceRef.local_path")
        if not create and not os.path.isdir(palace_path):
            raise PalaceNotFoundError(palace_path)
        handle = self._connect(palace_path, create=create, read_only=read_only)
        with handle.lock:
            row = handle.conn.execute(
                "SELECT id FROM collections WHERE name = ?",
                (collection_name,),
            ).fetchone()
            if row is None:
                if not create:
                    raise CollectionNotInitializedError(collection_name)
                from ..palace import mine_palace_lock

                with mine_palace_lock(palace_path):
                    handle.conn.execute(
                        "INSERT INTO collections(name, created_at) VALUES (?, ?)",
                        (collection_name, _utcnow()),
                    )
                    _bump_write_generation(handle.conn)
                    handle.conn.commit()
        return SQLiteExactCollection(handle, collection_name, backend=self)

    @staticmethod
    def _normalize_args(args, kwargs):
        if "palace" in kwargs:
            palace = kwargs.pop("palace")
            if not isinstance(palace, PalaceRef):
                raise TypeError("palace= must be a PalaceRef instance")
            collection_name = kwargs.pop("collection_name")
            create = bool(kwargs.pop("create", False))
            options = kwargs.pop("options", None) or {}
            read_only = bool(options.get("read_only", False))
            if args or kwargs:
                raise TypeError("unexpected arguments to get_collection")
            return palace, collection_name, create, read_only
        if args:
            palace_path = args[0]
            rest = list(args[1:])
            collection_name = kwargs.pop("collection_name", None) or (rest.pop(0) if rest else None)
            if collection_name is None:
                raise TypeError("collection_name is required")
            create = kwargs.pop("create", False)
            options = kwargs.pop("options", None) or {}
            read_only = bool(options.get("read_only", False))
            if rest:
                create = rest.pop(0)
            if rest or kwargs:
                raise TypeError("unexpected arguments to get_collection")
            return (
                PalaceRef(id=palace_path, local_path=palace_path),
                collection_name,
                bool(create),
                read_only,
            )
        if "palace_path" in kwargs:
            palace_path = kwargs.pop("palace_path")
            collection_name = kwargs.pop("collection_name")
            create = bool(kwargs.pop("create", False))
            options = kwargs.pop("options", None) or {}
            read_only = bool(options.get("read_only", False))
            if kwargs:
                raise TypeError("unexpected arguments to get_collection")
            return (
                PalaceRef(id=palace_path, local_path=palace_path),
                collection_name,
                create,
                read_only,
            )
        raise TypeError("get_collection requires palace= or a positional palace_path")

    def close_palace(self, palace: PalaceRef | str) -> None:
        path = palace.local_path if isinstance(palace, PalaceRef) else palace
        if path is None:
            return
        with self._clients_lock:
            self._palace_lifetimes.pop(path, None)
            cached_handles = [
                self._clients.pop(path, None),
                self._read_only_clients.pop(path, None),
            ]
        for cached in cached_handles:
            if cached is not None:
                with cached.lock:
                    cached.closed = True
                    cached.conn.close()

    def close(self) -> None:
        # Flip _closed under the registry lock so a concurrent _connect either
        # sees the flag or finishes before the handle snapshot is taken; a
        # connection can no longer slip into the registry after close().
        # Unlocked readers of _closed elsewhere are advisory fast-fails; the
        # locked recheck in _connect is the authoritative gate.
        with self._clients_lock:
            handles = list(self._clients.values()) + list(self._read_only_clients.values())
            self._clients.clear()
            self._read_only_clients.clear()
            self._palace_lifetimes.clear()
            self._closed = True
        for handle in handles:
            with handle.lock:
                handle.closed = True
                handle.conn.close()

    def health(self, palace: Optional[PalaceRef] = None) -> HealthStatus:
        if self._closed:
            return HealthStatus.unhealthy("backend closed")
        if palace and palace.local_path and not os.path.isfile(self._db_path(palace.local_path)):
            return HealthStatus.unhealthy("sqlite_exact database not found")
        return HealthStatus.healthy()

    @classmethod
    def detect(cls, path: str) -> bool:
        """Return True when ``path`` looks like a sqlite_exact palace.

        Verifies the SQLite magic header rather than file presence alone, for
        the same reason as :py:meth:`mempalace.backends.chroma.ChromaBackend.detect`:
        bare ``sqlite3.connect()`` against a missing path leaves a 0-byte file
        behind because the SQLite header is written on the first statement,
        not on connection. The 16-byte ``SQLite format 3\\x00`` magic prefix
        accepts every real palace while rejecting empty / garbage files.

        The probe goes through :func:`mempalace.backends._magic.has_sqlite_magic`
        and never opens a plain descriptor on the file: ``detect()`` runs on
        nearly every MCP tool call, and closing a non-SQLite descriptor on the
        database this backend already holds a WAL connection to drops every
        POSIX lock the process owns on that inode -- including the SHARED lock
        that stops an external ``close()`` from checkpointing and unlinking the
        live ``-wal`` / ``-shm`` sidecars.
        """
        return has_sqlite_magic(os.path.join(path, _DB_FILENAME))

    def create_collection(self, palace_path: str, collection_name: str) -> SQLiteExactCollection:
        return self.get_collection(palace_path, collection_name, create=True)

    def get_or_create_collection(self, palace_path: str, collection_name: str):
        return self.get_collection(palace_path, collection_name, create=True)

    def delete_collection(self, palace_path: str, collection_name: str) -> None:
        handle = self._connect(palace_path, create=False)
        with handle.lock:
            row = handle.conn.execute(
                "SELECT id FROM collections WHERE name = ?",
                (collection_name,),
            ).fetchone()
            if row is None:
                raise CollectionNotInitializedError(collection_name)
            collection_id = int(row[0])
            try:
                handle.conn.execute(
                    """
                    DELETE FROM docs_fts
                    WHERE rowid IN (
                        SELECT rowid FROM documents WHERE collection_id = ?
                    )
                    """,
                    (collection_id,),
                )
            except sqlite3.OperationalError:
                pass
            handle.conn.execute("DELETE FROM documents WHERE collection_id = ?", (collection_id,))
            handle.conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
            _bump_write_generation(handle.conn)
            handle.conn.commit()


__all__ = ["SQLiteExactBackend", "SQLiteExactCollection"]
