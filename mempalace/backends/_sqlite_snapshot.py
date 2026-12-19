"""Persistent snapshot of sqlite_exact's vector cache, so a restart does not re-read every embedding blob.

Enabled by ``MEMPALACE_SQLITE_EXACT_SNAPSHOT_DIR``; without it nothing here runs.

A full load reads the whole ``documents`` table (4.6 GB for 720k drawers: 12 s with a warm file cache, 45-70 s
cold). The snapshot is the loaded cache written as flat files that are mapped back in milliseconds:

    <root>/<palace key>/<collection>/CURRENT            name of the live snapshot directory (replaced atomically)
    <root>/<palace key>/<collection>/<snap>/mat.i8      int8 matrix, with spare rows behind it
    <root>/<palace key>/<collection>/<snap>/norms.f32   float32 norms, same row count
    <root>/<palace key>/<collection>/<snap>/ids.bin     ids joined by NUL
    <root>/<palace key>/<collection>/<snap>/combo.u32   per-row index into the table of (wing, room, source_file) dicts
    <root>/<palace key>/<collection>/<snap>/combos.json the distinct meta dicts
    <root>/<palace key>/<collection>/<snap>/journal-<pid>.log   ids changed by commits after the snapshot
    <root>/<palace key>/<collection>/<snap>/header.json written LAST: generation, counts, scale, CRC32 of every file

Changes made after the snapshot are known from the database itself: AFTER INSERT / UPDATE / DELETE triggers on
``documents`` append (op, rowid, collection_id, doc_id) to ``mp_snapshot_changes`` inside the writer's own
transaction, so every process and every code version that writes the file is recorded, and a rolled-back write
leaves nothing. A snapshot header holds the ``seq`` it is current to.

Correctness rules (a slow start is acceptable, a wrong answer is not):

* The snapshot is used only if every file matches the CRC32 in its header, the three triggers exist with exactly
  the expected SQL, the change table's AUTOINCREMENT counter has not gone backwards, and every seq between the
  snapshot's and the counter is present (a cleared table, a manual insert or delete, a counter reset all break that).
* Changes after the snapshot are replayed through the live cache's own patch routine, which re-reads those rows
  from SQLite by id (inserts, updates and deletes all end up as "what is the row now"); the row count must then
  equal the table's. A write that could move the int8 scale (see ``_scale_exact``) is not replayed.
* Anything else falls back to the full table scan, which then writes a fresh snapshot and truncates the log.
* Files go into a new directory, the header last, and ``CURRENT`` is switched with ``os.replace``; a kill at any
  point leaves the old snapshot or an incomplete directory nobody points at.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
import zlib
from typing import Optional

from ._numpy import np

logger = logging.getLogger(__name__)

SNAPSHOT_DIR_ENV = "MEMPALACE_SQLITE_EXACT_SNAPSHOT_DIR"
FORMAT_VERSION = 2
# Below this a full load is already instant and a snapshot would only add moving parts.
MIN_ROWS = 20000
# Spare rows behind the matrix, so own writes append in place (same number as the heap cache uses).
HEADROOM_ROWS = 8192
# Fold the change log into a new base after this many logged changes.
REBASE_ENTRIES = 5000
# A log longer than this is not replayed at start (a full scan is cheaper than a huge patch).
MAX_REPLAY = 200000
# Changes older than the newest base by this many are deleted when a base is written.
KEEP_MARGIN = 5000
_CHUNK = 16 * 1024 * 1024


def snapshot_root() -> Optional[str]:
    root = os.environ.get(SNAPSHOT_DIR_ENV, "").strip()
    return root or None


def _crc_array(arr) -> int:
    """CRC32 of an array's bytes, in chunks (no copy of a mapped matrix)."""
    flat = np.ascontiguousarray(arr).reshape(-1).view(np.uint8)
    crc = 0
    for start in range(0, flat.size, _CHUNK):
        crc = zlib.crc32(memoryview(flat[start : start + _CHUNK]), crc)
    return crc & 0xFFFFFFFF


def _crc_file(path: str) -> int:
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _collection_dir(root: str, palace_path: str, collection: str) -> str:
    key = hashlib.sha256(
        os.path.normcase(os.path.abspath(palace_path)).encode("utf-8")
    ).hexdigest()[:24]
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in collection)
    return os.path.join(root, key, safe)


CHANGES_TABLE = "mp_snapshot_changes"
_TRIGGER_PREFIX = "mp_snap1_"
_CREATE_TABLE_SQL = (
    f"CREATE TABLE IF NOT EXISTS {CHANGES_TABLE} ("
    "seq INTEGER PRIMARY KEY AUTOINCREMENT, op TEXT NOT NULL, rid INTEGER, "
    "collection_id INTEGER NOT NULL, doc_id TEXT NOT NULL, cols TEXT)"
)
_INSERT_PREFIX = f"INSERT INTO {CHANGES_TABLE}(op, rid, collection_id, doc_id, cols) "
TRIGGER_SQL = {
    _TRIGGER_PREFIX + "ins": (
        f"CREATE TRIGGER {_TRIGGER_PREFIX}ins AFTER INSERT ON documents BEGIN "
        + _INSERT_PREFIX
        + "VALUES ('I', NEW.rowid, NEW.collection_id, NEW.id, 'emd'); END"
    ),
    _TRIGGER_PREFIX + "del": (
        f"CREATE TRIGGER {_TRIGGER_PREFIX}del AFTER DELETE ON documents BEGIN "
        + _INSERT_PREFIX
        + "VALUES ('D', OLD.rowid, OLD.collection_id, OLD.id, 'emd'); END"
    ),
    _TRIGGER_PREFIX + "upd": (
        f"CREATE TRIGGER {_TRIGGER_PREFIX}upd AFTER UPDATE ON documents WHEN "
        "OLD.embedding IS NOT NEW.embedding OR OLD.metadata_json IS NOT NEW.metadata_json "
        "OR OLD.document IS NOT NEW.document OR OLD.id IS NOT NEW.id "
        "OR OLD.collection_id IS NOT NEW.collection_id BEGIN "
        + _INSERT_PREFIX
        + "SELECT 'D', OLD.rowid, OLD.collection_id, OLD.id, 'k' "
        "WHERE OLD.id IS NOT NEW.id OR OLD.collection_id IS NOT NEW.collection_id; "
        + _INSERT_PREFIX
        + "VALUES ('U', NEW.rowid, NEW.collection_id, NEW.id, "
        "(CASE WHEN OLD.embedding IS NOT NEW.embedding THEN 'e' ELSE '' END) || "
        "(CASE WHEN OLD.metadata_json IS NOT NEW.metadata_json THEN 'm' ELSE '' END) || "
        "(CASE WHEN OLD.document IS NOT NEW.document THEN 'd' ELSE '' END)); END"
    ),
}


def triggers_state(conn) -> str:
    """'ok' (all three present with exactly the expected SQL and the table exists), 'missing' or 'altered'."""
    rows = {
        name: sql
        for name, sql in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND name LIKE ?",
            (_TRIGGER_PREFIX + "%",),
        )
    }
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (CHANGES_TABLE,)
    ).fetchone()
    if not rows and not table:
        return "missing"
    if table is None or set(rows) != set(TRIGGER_SQL):
        return "altered" if rows or table else "missing"
    for name, expected in TRIGGER_SQL.items():
        if " ".join((rows[name] or "").split()) != " ".join(expected.split()):
            return "altered"
    return "ok"


EPOCH_KEY = "mp_snapshot_epoch"


def read_epoch(cur) -> Optional[str]:
    row = cur.execute("SELECT value FROM meta WHERE key = ?", (EPOCH_KEY,)).fetchone()
    return row[0] if row else None


def install_triggers(conn) -> str:
    """Create (or repair) the change table and triggers in ONE transaction; idempotent. Returns the state before.

    Additive only: a new table and three triggers that write that table. ``documents`` rows, indexes and the
    existing code paths are untouched, so code that does not know about them keeps working.
    """
    before = triggers_state(conn)
    if before == "ok":
        return before
    conn.execute("BEGIN IMMEDIATE")
    try:
        for name in TRIGGER_SQL:
            conn.execute(f"DROP TRIGGER IF EXISTS {name}")
        conn.execute(_CREATE_TABLE_SQL)
        for sql in TRIGGER_SQL.values():
            conn.execute(sql)
        # Writes made while the triggers were absent or different are not in the log: a new epoch tells every
        # snapshot (and every live cache) taken under the old one that it cannot be brought up to date from the log.
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (EPOCH_KEY, uuid.uuid4().hex),
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return before


def current_seq(cur) -> int:
    """The change table's AUTOINCREMENT high-water mark (0 when nothing was ever logged)."""
    row = cur.execute("SELECT seq FROM sqlite_sequence WHERE name = ?", (CHANGES_TABLE,)).fetchone()
    return int(row[0]) if row else 0


def changes_since(cur, base_seq: int, seq_now: int, collection_id: int):
    """Ids changed in ``collection_id`` after ``base_seq`` up to ``seq_now``, or None if the log cannot be trusted.

    The log is trusted only if the counter has not moved backwards and every seq in (base_seq, seq_now] is present.
    """
    if seq_now < base_seq:
        return None  # counter reset, or the database is older than the snapshot
    if seq_now == base_seq:
        return set()
    if seq_now - base_seq > MAX_REPLAY:
        return None
    present = cur.execute(
        f"SELECT COUNT(*), MAX(seq) FROM {CHANGES_TABLE} WHERE seq > ? AND seq <= ?",
        (base_seq, seq_now),
    ).fetchone()
    if int(present[0]) != seq_now - base_seq or int(present[1] or 0) != seq_now:
        return None
    ids: set[str] = set()
    for (doc_id,) in cur.execute(
        f"SELECT DISTINCT doc_id FROM {CHANGES_TABLE} WHERE seq > ? AND seq <= ? AND collection_id = ?",
        (base_seq, seq_now, collection_id),
    ):
        ids.add(doc_id)
    return ids


def truncate_log(conn, base_seq: int) -> None:
    """Drop log rows that every snapshot we would still use has absorbed (keeps KEEP_MARGIN extra)."""
    upto = base_seq - KEEP_MARGIN
    if upto <= 0:
        return
    conn.execute(f"DELETE FROM {CHANGES_TABLE} WHERE seq <= ?", (upto,))
    conn.commit()


class SnapshotState:
    """The snapshot a handle's cache for one collection is based on."""

    def __init__(self, directory: str, seq: int):
        self.directory = directory
        self.seq = seq  # change-log position of the base files


def save(root, palace_path, collection, entry, seq, count, peak, epoch):
    """Write ``entry`` (ids, mat, norms, metas, scale) as a new snapshot; returns (state, header) or None."""
    ids, mat, norms, metas, scale = entry
    n = len(ids)
    if scale is None or n < MIN_ROWS or seq is None:
        return None
    if any("\x00" in i for i in ids):
        return None
    base = _collection_dir(root, palace_path, collection)
    name = f"snap-{seq}-{int(time.time() * 1000)}-{os.getpid()}"
    directory = os.path.join(base, name)
    os.makedirs(directory, exist_ok=True)
    dim = int(mat.shape[1])
    combos: dict[tuple, int] = {}
    combo_dicts: list[dict] = []
    index = np.empty(n, dtype=np.uint32)
    last_meta, last_code = None, 0
    for i, meta in enumerate(metas):
        if meta is last_meta:  # shared dicts: consecutive rows usually repeat
            index[i] = last_code
            continue
        key = tuple(sorted(meta.items()))
        code = combos.get(key)
        if code is None:
            code = len(combo_dicts)
            combos[key] = code
            combo_dicts.append(dict(meta))
        index[i] = code
        last_meta, last_code = meta, code
    total = n + HEADROOM_ROWS
    files = {}

    def write(
        fname: str, data: bytes | None = None, array=None, headroom_rows: int = 0, row_shape=()
    ):
        path = os.path.join(directory, fname)
        with open(path, "wb") as f:
            if array is not None:
                a = np.ascontiguousarray(array[:n])
                for start in range(0, a.shape[0], 1 << 16):
                    f.write(memoryview(a[start : start + (1 << 16)]).cast("B"))
                crc = _crc_array(a)
                if headroom_rows:
                    f.truncate(
                        a.nbytes
                        + headroom_rows * int(np.prod(row_shape or (1,))) * a.dtype.itemsize
                    )
            else:
                f.write(data)
                crc = zlib.crc32(data) & 0xFFFFFFFF
            f.flush()
            os.fsync(f.fileno())
        files[fname] = {"crc": crc, "size": os.path.getsize(path)}

    write("mat.i8", array=mat, headroom_rows=HEADROOM_ROWS, row_shape=(dim,))
    write("norms.f32", array=norms, headroom_rows=HEADROOM_ROWS)
    write("ids.bin", data="\x00".join(ids).encode("utf-8"))
    write("combo.u32", array=index)
    write("combos.json", data=json.dumps(combo_dicts, separators=(",", ":")).encode("utf-8"))
    header = {
        "version": FORMAT_VERSION,
        "collection": collection,
        "dim": dim,
        "n": n,
        "total_rows": total,
        "seq": int(seq),
        "epoch": epoch,
        "count": int(count),
        "scale": [float(x) for x in scale],
        "peak": [float(x) for x in peak],
        "files": files,
    }
    tmp = os.path.join(directory, "header.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(header, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(
        tmp, os.path.join(directory, "header.json")
    )  # the header is the commit point of this directory
    pointer = os.path.join(base, f"CURRENT.tmp-{os.getpid()}")
    with open(pointer, "w", encoding="utf-8") as f:
        f.write(name)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pointer, os.path.join(base, "CURRENT"))
    _prune(base, keep=name)
    return SnapshotState(directory, int(seq)), header


def map_arrays(directory: str, header: dict):
    """(matrix, norms) of a snapshot just written, mapped copy-on-write and trimmed to its ``n`` rows."""
    n, dim, total = int(header["n"]), int(header["dim"]), int(header["total_rows"])
    mat = np.memmap(os.path.join(directory, "mat.i8"), dtype=np.int8, mode="r", shape=(total, dim))
    norms = np.memmap(
        os.path.join(directory, "norms.f32"), dtype=np.float32, mode="r", shape=(total,)
    )
    return mat[:n], norms[:n]


def remove_work_files(directory: str) -> None:
    """Delete ``work-*.i8`` working copies in a snapshot directory (Windows refuses while one is still mapped)."""
    try:
        names = [n for n in os.listdir(directory) if n.startswith("work-") and n.endswith(".i8")]
    except OSError:
        return
    for n in names:
        try:
            os.remove(os.path.join(directory, n))
        except OSError:
            pass


def _prune(base: str, keep: str) -> None:
    """Remove superseded snapshot directories; ones still mapped by this or another process stay for next time."""
    import shutil

    try:
        names = [d for d in os.listdir(base) if d.startswith("snap-") and d != keep]
    except OSError:
        return
    names.sort(key=lambda d: os.path.getmtime(os.path.join(base, d)))
    for d in names[
        :-1
    ]:  # keep the newest superseded one as a fallback for a process still reading it
        shutil.rmtree(os.path.join(base, d), ignore_errors=True)
    for d in names[
        -1:
    ]:  # the one kept is a fallback for its snapshot files only; its working copy is dead weight
        remove_work_files(os.path.join(base, d))


def _why(code: str):
    """Log why a snapshot was not used (it then falls back to the full scan) and return None."""
    logger.info("sqlite_exact snapshot not used: %s", code)
    return None


def try_load(
    root,
    palace_path,
    collection,
    cur,
    collection_id,
    expected_dim,
    seq_now,
    epoch,
    apply_delta,
    install,
    set_peak,
):
    """Return (entry, state) from the snapshot, or None (``seq_now`` = the change log's counter, read by the caller). ``apply_delta(changed_ids) -> bool`` patches the
    installed entry from SQLite; ``install(entry)`` makes it the handle's cache entry for the replay."""
    base = _collection_dir(root, palace_path, collection)
    try:
        with open(os.path.join(base, "CURRENT"), encoding="utf-8") as f:
            name = f.read().strip()
        directory = os.path.join(base, name)
        with open(os.path.join(directory, "header.json"), encoding="utf-8") as f:
            header = json.load(f)
    except (OSError, ValueError):
        return _why("no snapshot or header")
    try:
        if header.get("version") != FORMAT_VERSION or header.get("collection") != collection:
            return _why("format or collection mismatch")
        n, dim, total = int(header["n"]), int(header["dim"]), int(header["total_rows"])
        if expected_dim is not None and dim != expected_dim:
            return _why("dimension mismatch")
        for fname, info in header["files"].items():
            if os.path.getsize(os.path.join(directory, fname)) != info["size"]:
                return _why("file size mismatch")
        if "peak" not in header:
            return _why("header without peak")
        set_peak(np.asarray(header["peak"], dtype=np.float32))
        if epoch is None or header.get("epoch") != epoch:
            return _why(
                "trigger epoch changed"
            )  # the log may have missed writes (triggers were absent or changed since the snapshot)
        snap_seq = int(header["seq"])
        changed = changes_since(cur, snap_seq, seq_now, collection_id)
        if changed is None:
            return _why("change log not trustworthy (gap, reset, too long)")
        mat_map = np.memmap(
            os.path.join(directory, "mat.i8"), dtype=np.int8, mode="r", shape=(total, dim)
        )
        norm_map = np.memmap(
            os.path.join(directory, "norms.f32"), dtype=np.float32, mode="r", shape=(total,)
        )
        combo = np.fromfile(os.path.join(directory, "combo.u32"), dtype=np.uint32)
        with open(os.path.join(directory, "ids.bin"), "rb") as f:
            ids_raw = f.read()
        with open(os.path.join(directory, "combos.json"), "rb") as f:
            combos_raw = f.read()
        files = header["files"]
        if (
            zlib.crc32(ids_raw) & 0xFFFFFFFF != files["ids.bin"]["crc"]
            or zlib.crc32(combos_raw) & 0xFFFFFFFF != files["combos.json"]["crc"]
            or _crc_array(combo) != files["combo.u32"]["crc"]
            or _crc_array(mat_map[:n]) != files["mat.i8"]["crc"]
            or _crc_array(norm_map[:n]) != files["norms.f32"]["crc"]
        ):
            return _why("checksum mismatch")
        ids = ids_raw.decode("utf-8").split("\x00") if n else []
        if len(ids) != n or combo.size != n:
            return _why("ids or metadata size mismatch")
        combo_dicts = json.loads(combos_raw)
        if n and int(combo.max()) >= len(combo_dicts):
            return _why("metadata index out of range")
        metas = [combo_dicts[c] for c in combo.tolist()]
        scale = np.asarray(header["scale"], dtype=np.float32)
        entry = (ids, mat_map[:n], norm_map[:n], metas, scale)
        if changed:
            install(entry)
            if not apply_delta(changed):
                return _why("replay refused (int8 scale would move)")
            entry = install(None)  # the patched entry
        count_now = int(
            cur.execute(
                "SELECT COUNT(*) FROM documents WHERE collection_id = ?", (collection_id,)
            ).fetchone()[0]
        )
        # Rows without a usable vector are absent from the cache by design; their number must not have moved
        # once the replay is done (the header's count is the table's count when it was written).
        if count_now - len(entry[0]) != int(header["count"]) - n:
            return _why("row count differs after replay")
        remove_work_files(
            directory
        )  # left by a process that was killed; a live one's stays (still mapped)
        state = SnapshotState(directory, snap_seq)
        return entry, state
    except Exception:
        logger.warning("sqlite_exact snapshot unusable; doing a full load", exc_info=True)
        return _why("unreadable snapshot")
