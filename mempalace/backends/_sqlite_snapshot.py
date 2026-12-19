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

Correctness rules (a slow start is acceptable, a wrong answer is not):

* The snapshot is used only if every file matches the CRC32 in its header and the header matches the database:
  ``write_generation`` and the table's (count, max rowid, sum of rowids) when no commit followed it.
* Commits after the snapshot are known only through the journal this process appends after each commit (the same
  changed-id sets the in-memory cache already patches from). They are replayed with the cache's own patch routine,
  which re-reads those rows from SQLite, so updates and deletes are handled by the rules the live cache uses.
  The journal must cover every generation from the snapshot's up to the database's, with no unknown ("None") entry;
  a gap (a commit by a process that keeps no journal, a kill between commit and journal write) means rebuild.
* Anything else (generation lower than the snapshot's, a changed CRC, a different row count after replay,
  an unreadable file) falls back to the full table scan, which then writes a fresh snapshot.
* Files are written into a new directory, the header last, and ``CURRENT`` is switched with ``os.replace``; a kill
  at any point leaves either the old snapshot or an incomplete directory nobody points at.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import zlib
from typing import Optional

from ._numpy import np

logger = logging.getLogger(__name__)

SNAPSHOT_DIR_ENV = "MEMPALACE_SQLITE_EXACT_SNAPSHOT_DIR"
FORMAT_VERSION = 1
# Below this a full load is already instant and a snapshot would only add moving parts.
MIN_ROWS = 20000
# Spare rows behind the matrix, so own writes append in place (same number as the heap cache uses).
HEADROOM_ROWS = 8192
# Fold the journal into a new base after this many committed writes or changed ids.
REBASE_ENTRIES = 5000
REBASE_IDS = 50000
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


def db_stats(cur, collection_id: int) -> tuple[int, int, int]:
    """(row count, max rowid, sum of rowids) of the collection, from the collection index alone."""
    row = cur.execute(
        "SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(SUM(rowid), 0) FROM documents WHERE collection_id = ?",
        (collection_id,),
    ).fetchone()
    return int(row[0]), int(row[1]), int(row[2])


class SnapshotState:
    """The snapshot a handle is journaling to for one collection."""

    def __init__(self, directory: str, generation: int):
        self.directory = directory
        self.generation = generation  # generation of the base files
        self.entries = 0
        self.ids = 0
        self._journal = None
        self.broken = False

    def append(self, generation: int, collection: str, ids) -> None:
        """Record one committed write (``ids`` None = unknown). Never raises: a lost entry only costs a rebuild."""
        if self.broken:
            return
        try:
            if self._journal is None:
                self._journal = open(
                    os.path.join(self.directory, f"journal-{os.getpid()}.log"), "ab", buffering=0
                )
            body = json.dumps(
                {"g": generation, "c": collection, "i": None if ids is None else sorted(ids)},
                separators=(",", ":"),
            )
            raw = body.encode("utf-8")
            self._journal.write(
                raw + b"\t" + format(zlib.crc32(raw) & 0xFFFFFFFF, "08x").encode() + b"\n"
            )
            self.entries += 1
            self.ids += 0 if ids is None else len(ids)
        except Exception:
            logger.debug("sqlite_exact snapshot journal append failed", exc_info=True)
            self.broken = True

    def needs_rebase(self) -> bool:
        return self.broken or self.entries >= REBASE_ENTRIES or self.ids >= REBASE_IDS

    def close(self) -> None:
        if self._journal is not None:
            try:
                self._journal.close()
            except Exception:
                pass
            self._journal = None


def _read_journals(directory: str) -> Optional[dict[int, tuple[str, Optional[list]]]]:
    """generation -> (collection, ids or None) from every journal file; None if any file has a bad line mid-file."""
    entries: dict[int, tuple[str, Optional[list]]] = {}
    for name in os.listdir(directory):
        if not (name.startswith("journal-") and name.endswith(".log")):
            continue
        with open(os.path.join(directory, name), "rb") as f:
            lines = f.read().split(b"\n")
        for index, line in enumerate(lines):
            if not line:
                continue
            raw, _, crc = line.rpartition(b"\t")
            if not raw or format(zlib.crc32(raw) & 0xFFFFFFFF, "08x").encode() != crc:
                if index == len(lines) - 1 or (index == len(lines) - 2 and not lines[-1]):
                    break  # a torn last line (killed mid-write): its generation is simply missing
                return None
            rec = json.loads(raw)
            entries[int(rec["g"])] = (rec["c"], rec["i"])
    return entries


def save(root, palace_path, collection, entry, generation, stats, peak):
    """Write ``entry`` (ids, mat, norms, metas, scale) as a new snapshot; returns (state to journal to, header) or None."""
    ids, mat, norms, metas, scale = entry
    n = len(ids)
    if scale is None or n < MIN_ROWS or generation is None:
        return None
    if any("\x00" in i for i in ids):
        return None
    base = _collection_dir(root, palace_path, collection)
    name = f"snap-{generation}-{int(time.time() * 1000)}-{os.getpid()}"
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
        "generation": int(generation),
        "count": stats[0],
        "max_rowid": stats[1],
        "sum_rowid": stats[2],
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
    return SnapshotState(directory, int(generation)), header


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


def try_load(
    root,
    palace_path,
    collection,
    cur,
    collection_id,
    expected_dim,
    generation_sql,
    apply_delta,
    install,
    set_peak,
):
    """Return (entry, state) from the snapshot, or None. ``apply_delta(changed_ids) -> bool`` patches the
    installed entry from SQLite; ``install(entry)`` makes it the handle's cache entry for the replay."""
    base = _collection_dir(root, palace_path, collection)
    try:
        with open(os.path.join(base, "CURRENT"), encoding="utf-8") as f:
            name = f.read().strip()
        directory = os.path.join(base, name)
        with open(os.path.join(directory, "header.json"), encoding="utf-8") as f:
            header = json.load(f)
    except (OSError, ValueError):
        return None
    try:
        if header.get("version") != FORMAT_VERSION or header.get("collection") != collection:
            return None
        n, dim, total = int(header["n"]), int(header["dim"]), int(header["total_rows"])
        if expected_dim is not None and dim != expected_dim:
            return None
        for fname, info in header["files"].items():
            if os.path.getsize(os.path.join(directory, fname)) != info["size"]:
                return None
        if "peak" not in header:
            return None
        set_peak(np.asarray(header["peak"], dtype=np.float32))
        db_gen = cur.execute(*generation_sql).fetchone()
        db_gen = int(db_gen[0]) if db_gen else None
        snap_gen = int(header["generation"])
        if db_gen is None or db_gen < snap_gen:
            return None  # the database is older than the snapshot (restored or rolled back)
        journal = None
        if db_gen > snap_gen:
            journal = _read_journals(directory)
            if journal is None:
                return None
            changed: set[str] = set()
            for g in range(snap_gen + 1, db_gen + 1):
                rec = journal.get(g)
                if rec is None or rec[1] is None:
                    return None  # a commit nobody journaled, or one that did not say which rows
                if rec[0] == collection:
                    changed.update(rec[1])
        stats = db_stats(cur, collection_id)
        if db_gen == snap_gen and stats != (
            header["count"],
            header["max_rowid"],
            header["sum_rowid"],
        ):
            return None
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
            return None
        ids = ids_raw.decode("utf-8").split("\x00") if n else []
        if len(ids) != n or combo.size != n:
            return None
        combo_dicts = json.loads(combos_raw)
        if n and int(combo.max()) >= len(combo_dicts):
            return None
        metas = [combo_dicts[c] for c in combo.tolist()]
        scale = np.asarray(header["scale"], dtype=np.float32)
        entry = (ids, mat_map[:n], norm_map[:n], metas, scale)
        if db_gen > snap_gen and changed:
            install(entry)
            if not apply_delta(changed):
                return None
            entry = install(None)  # the patched entry
        count_now = stats[0] if db_gen == snap_gen else db_stats(cur, collection_id)[0]
        # Rows without a usable vector are absent from the cache by design; their number must not have moved.
        if count_now - len(entry[0]) != int(header["count"]) - n:
            return None
        remove_work_files(
            directory
        )  # left by a process that was killed; a live one's stays (still mapped)
        state = SnapshotState(directory, snap_gen)
        state.entries = 0 if journal is None else len(journal)
        return entry, state
    except Exception:
        logger.warning("sqlite_exact snapshot unusable; doing a full load", exc_info=True)
        return None
