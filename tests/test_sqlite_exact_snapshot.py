"""The sqlite_exact vector-cache snapshot must never change an answer: slow start is fine, a wrong answer is not."""

import os
import random
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from mempalace.backends import _sqlite_snapshot as snap
from mempalace.backends.sqlite_exact import SQLiteExactBackend

DIM = 24
COLL = "mempalace_drawers"


@pytest.fixture(autouse=True)
def small_snapshots(monkeypatch):
    monkeypatch.setattr(snap, "MIN_ROWS", 50)
    monkeypatch.setattr(snap, "HEADROOM_ROWS", 64)


def _open(palace, root=None, monkeypatch=None):
    if root is not None:
        monkeypatch.setenv(snap.SNAPSHOT_DIR_ENV, str(root))
    else:
        monkeypatch.delenv(snap.SNAPSHOT_DIR_ENV, raising=False)
    backend = SQLiteExactBackend()
    return backend, backend.get_collection(str(palace), COLL, create=True)


def _vec(rng):
    v = rng.normal(size=DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _fill(col, rng, n, start=0, wing="w"):
    vectors = [_vec(rng) for _ in range(n)]
    if start == 0:
        # d0 is the anchor: it holds every dimension's largest |value|, so ordinary rows never move a peak.
        vectors[0] = [3.0] * DIM
    col.add(
        ids=[f"d{start + i}" for i in range(n)],
        documents=[f"doc {start + i}" for i in range(n)],
        metadatas=[
            {"wing": f"{wing}{(start + i) % 3}", "room": "r", "source_file": f"f{(start + i) % 7}"}
            for i in range(n)
        ],
        embeddings=vectors,
    )


class _Answer:
    """One query's answer; equal when ids and metadata match and distances agree to 2e-6.

    A patched row's norm is computed on a different slice than in a full load, so its float32 distance can differ
    in the last bit; that is far below anything that reorders results except exact ties.
    """

    def __init__(self, ids, distances, metas):
        self.ids, self.distances, self.metas = ids, distances, metas

    def __eq__(self, other):
        return (
            self.ids == other.ids
            and self.metas == other.metas
            and len(self.distances) == len(other.distances)
            and all(abs(a - b) <= 2e-6 for a, b in zip(self.distances, other.distances))
        )

    def __iter__(self):
        return iter((self.ids, self.distances, self.metas))

    def __repr__(self):
        return f"Answer({self.ids[:3]}.., {self.distances[:2]}..)"


def _answers(col, queries, k=10):
    out = []
    for q in queries:
        res = col.query(query_embeddings=[q], n_results=k, include=["distances", "metadatas"])
        out.append(_Answer(res.ids[0], list(res.distances[0]), res.metadatas[0]))
    return out


def _full_scan_answers(palace, queries, monkeypatch):
    backend, col = _open(palace, None, monkeypatch)
    try:
        return _answers(col, queries)
    finally:
        backend.close()


def _count_full_loads(monkeypatch):
    calls = []
    original = SQLiteExactBackend  # noqa: F841
    from mempalace.backends import sqlite_exact as module

    real = module.SQLiteExactCollection._load_cache_entry_full

    def counting(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(module.SQLiteExactCollection, "_load_cache_entry_full", counting)
    return calls


def _queries(rng, n=20):
    return [_vec(rng) for _ in range(n)]


def test_snapshot_round_trip_matches_a_full_scan_and_skips_the_scan(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    root = tmp_path / "snap"
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    _fill(col, rng, 400)
    qs = _queries(rng)
    first = _answers(col, qs)
    backend.close()
    calls = _count_full_loads(monkeypatch)
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    again = _answers(col, qs)
    backend.close()
    assert calls == []  # served from the snapshot, no full table scan
    assert again == first == _full_scan_answers(tmp_path / "p", qs, monkeypatch)


def test_commits_after_the_snapshot_are_replayed_including_deletes_and_updates(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(2)
    root = tmp_path / "snap"
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)  # load + base snapshot
    _fill(col, rng, 40, start=300)
    col.delete(ids=["d3", "d4", "d299"])
    col.update(ids=["d10"], embeddings=[_vec(rng)])
    col.upsert(
        ids=["d11", "brand-new"],
        documents=["u", "v"],
        metadatas=[{"wing": "w0"}, {"wing": "w1"}],
        embeddings=[_vec(rng), _vec(rng)],
    )
    backend.close()
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == []
    assert not any(i in ("d3", "d4", "d299") for ids, _, _ in got for i in ids)
    assert got == _full_scan_answers(tmp_path / "p", qs, monkeypatch)


def test_random_sequences_with_kills_always_match_a_full_scan(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    py = random.Random(3)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 200)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    next_id = 200
    live = {f"d{i}" for i in range(200)}
    backend.close()
    for round_ in range(14):
        backend, col = _open(palace, root, monkeypatch)
        for _ in range(py.randint(1, 4)):
            op = py.choice(["add", "delete", "update", "upsert"])
            if op == "add":
                n = py.randint(1, 30)
                _fill(col, rng, n, start=next_id)
                live |= {f"d{next_id + i}" for i in range(n)}
                next_id += n
            elif op == "delete" and len(live) > 60:
                victims = py.sample(sorted(live - {"d0"}), py.randint(1, 20))
                col.delete(ids=victims)
                live -= set(victims)
            elif op == "update":
                targets = py.sample(sorted(live - {"d0"}), py.randint(1, 5))
                col.update(ids=targets, embeddings=[_vec(rng) for _ in targets])
            else:
                targets = py.sample(sorted(live - {"d0"}), 2) + [f"u{round_}"]
                col.upsert(
                    ids=targets,
                    documents=["u"] * 3,
                    metadatas=[{"wing": "w0"}] * 3,
                    embeddings=[_vec(rng) for _ in targets],
                )
                live |= set(targets)
        qs = _queries(rng, 8)
        got = _answers(col, qs)
        # close() writes nothing to the snapshot: the journal is appended per commit, so a stop is the same as a kill.
        # (An abandoned backend would leave its background warmer polling and counting loads in later tests.)
        backend.close()
        assert got == _full_scan_answers(palace, qs, monkeypatch), f"round {round_}"
        assert not any(i not in live for ids, _, _ in got for i in ids)


def test_a_killed_process_leaves_a_snapshot_the_next_start_can_use(tmp_path, monkeypatch):
    rng = np.random.default_rng(4)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    repo = os.path.dirname(
        os.path.dirname(
            os.path.abspath(
                snap.__file__.replace("mempalace\\backends", "").replace("mempalace/backends", "")
            )
        )
    )
    code = textwrap.dedent(
        f"""
        import os, sys
        sys.path.insert(0, {repo!r})
        import numpy as np
        from mempalace.backends import _sqlite_snapshot as snap
        snap.MIN_ROWS = 50
        snap.HEADROOM_ROWS = 64
        from mempalace.backends.sqlite_exact import SQLiteExactBackend
        b = SQLiteExactBackend(); c = b.get_collection({str(palace)!r}, {COLL!r}, create=True)
        c.query(query_embeddings=[[0.1] * {DIM}], n_results=1)
        rng = np.random.default_rng(9)
        v = rng.normal(size=(2, {DIM}))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        c.add(ids=["k1", "k2"], documents=["a", "b"], metadatas=[{{"wing": "w0"}}] * 2, embeddings=v.tolist())
        c.delete(ids=["d5"])
        os._exit(9)  # no close, no flush
        """
    )
    env = dict(os.environ, **{snap.SNAPSHOT_DIR_ENV: str(root)})
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 9, done.stderr[-500:]
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(palace, root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == []
    assert got == _full_scan_answers(palace, qs, monkeypatch)


def _snapshot_dir(root):
    found = []
    for dirpath, _dirs, files in os.walk(root):
        if "header.json" in files:
            found.append(dirpath)
    assert len(found) >= 1
    return sorted(found, key=os.path.getmtime)[-1]


@pytest.mark.parametrize("victim", ["mat.i8", "norms.f32", "ids.bin", "combo.u32", "combos.json"])
def test_a_changed_byte_falls_back_to_a_full_scan(tmp_path, monkeypatch, victim):
    rng = np.random.default_rng(5)
    root = tmp_path / "snap"
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    path = os.path.join(_snapshot_dir(root), victim)
    with open(path, "r+b") as f:
        f.seek(7)
        byte = f.read(1)
        f.seek(7)
        f.write(bytes([byte[0] ^ 0x01]))
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == [1]  # the damaged snapshot was refused
    assert got == _full_scan_answers(tmp_path / "p", qs, monkeypatch)


def test_writes_by_a_process_that_does_not_know_about_snapshots_are_replayed(tmp_path, monkeypatch):
    rng = np.random.default_rng(6)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    # Snapshots switched off: this process never touches the snapshot, but the database triggers log its writes.
    backend, col = _open(palace, None, monkeypatch)
    col.delete(ids=["d1", "d2"])
    _fill(col, rng, 5, start=900)
    col.update(ids=["d7"], metadatas=[{"wing": "moved", "room": "r2"}])
    backend.close()
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(palace, root, monkeypatch)
    got = _answers(col, qs)
    moved = col.query(query_embeddings=[_vec(rng)], n_results=300, where={"wing": "moved"})
    backend.close()
    assert calls == []
    assert moved.ids[0] == ["d7"]
    assert got == _full_scan_answers(palace, qs, monkeypatch)
    assert not any(i in ("d1", "d2") for ids, _, _ in got for i in ids)


def _raw(palace):
    import sqlite3

    return sqlite3.connect(str(palace / "sqlite_exact.sqlite3"))


def _write_then_break(tmp_path, monkeypatch, breaker):
    """Build a snapshot, let `breaker` damage the change log / triggers (with unlogged writes where relevant),
    then check the next start falls back to the full scan and answers like it."""
    rng = np.random.default_rng(14)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    breaker(palace, rng)
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(palace, root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == [1]
    assert got == _full_scan_answers(palace, qs, monkeypatch)
    # and the rebuilt snapshot is good again
    calls.clear()
    backend, col = _open(palace, root, monkeypatch)
    again = _answers(col, qs)
    backend.close()
    assert calls == [] and again == got


def test_dropped_triggers_with_writes_in_the_gap_fall_back_and_rebuild(tmp_path, monkeypatch):
    def breaker(palace, rng):
        conn = _raw(palace)
        for name in snap.TRIGGER_SQL:
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DELETE FROM documents WHERE id IN ('d3', 'd4')")  # nobody logs this
        conn.commit()
        conn.close()

    _write_then_break(tmp_path, monkeypatch, breaker)


def test_a_cleared_change_log_falls_back(tmp_path, monkeypatch):
    def breaker(palace, rng):
        backend, col = _open(palace, tmp_path / "snap", monkeypatch)
        _fill(col, rng, 4, start=700)
        backend.close()
        conn = _raw(palace)
        conn.execute(f"DELETE FROM {snap.CHANGES_TABLE}")
        conn.commit()
        conn.close()

    _write_then_break(tmp_path, monkeypatch, breaker)


def test_a_skipped_sequence_number_falls_back(tmp_path, monkeypatch):
    def breaker(palace, rng):
        conn = _raw(palace)
        conn.execute(
            f"INSERT INTO {snap.CHANGES_TABLE}(seq, op, rid, collection_id, doc_id, cols) VALUES (999999, 'I', 1, 1, 'x', 'e')"
        )
        conn.commit()
        conn.close()

    _write_then_break(tmp_path, monkeypatch, breaker)


def test_altered_trigger_sql_falls_back(tmp_path, monkeypatch):
    def breaker(palace, rng):
        conn = _raw(palace)
        conn.execute(f"DROP TRIGGER {next(iter(snap.TRIGGER_SQL))}")
        conn.execute(
            "CREATE TRIGGER mp_snap1_ins AFTER INSERT ON documents BEGIN SELECT 1; END"
        )  # same name, does nothing
        conn.commit()
        conn.close()

    _write_then_break(tmp_path, monkeypatch, breaker)


def test_triggers_only_write_the_side_table_and_old_code_paths_are_unaffected(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(15)
    backend, col = _open(tmp_path / "p", tmp_path / "snap", monkeypatch)
    _fill(col, rng, 100)
    backend.close()
    conn = _raw(tmp_path / "p")
    before = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    # a writer that knows nothing about the log: plain SQL, including a failing statement and a rollback
    conn.execute("BEGIN")
    conn.execute("DELETE FROM documents WHERE id = 'd5'")
    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == before
    logged = conn.execute(f"SELECT COUNT(*) FROM {snap.CHANGES_TABLE}").fetchone()[0]
    conn.execute("BEGIN")
    conn.execute("UPDATE documents SET updated_at = 'x' WHERE id = 'd6'")  # not a logged column
    conn.commit()
    assert conn.execute(f"SELECT COUNT(*) FROM {snap.CHANGES_TABLE}").fetchone()[0] == logged
    seq = conn.execute(
        "SELECT seq FROM sqlite_sequence WHERE name = ?", (snap.CHANGES_TABLE,)
    ).fetchone()[0]
    conn.execute("UPDATE documents SET metadata_json = '{\"wing\": \"z\"}' WHERE id = 'd6'")
    conn.commit()
    assert (
        conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = ?", (snap.CHANGES_TABLE,)
        ).fetchone()[0]
        == seq + 1
    )
    row = conn.execute(
        f"SELECT op, doc_id, cols FROM {snap.CHANGES_TABLE} ORDER BY seq DESC LIMIT 1"
    ).fetchone()
    assert row == ("U", "d6", "m")
    conn.close()


def test_a_database_rolled_back_below_the_snapshot_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        snap, "REBASE_ENTRIES", 1
    )  # fold the journal into a new base at the next query
    rng = np.random.default_rng(7)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    backend.close()  # database at generation G1
    older = tmp_path / "older.sqlite3"
    shutil.copy(palace / "sqlite_exact.sqlite3", older)
    backend, col = _open(palace, root, monkeypatch)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    _fill(col, rng, 30, start=300)
    col.delete(ids=["d9"])
    col.query(
        query_embeddings=[_vec(rng)], n_results=1
    )  # the base snapshot is now newer than `older`
    backend.close()
    for suffix in ("", "-wal", "-shm"):
        try:
            os.remove(str(palace / "sqlite_exact.sqlite3") + suffix)
        except OSError:
            pass
    shutil.copy(
        older, palace / "sqlite_exact.sqlite3"
    )  # the database goes back in time; the snapshot does not
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(palace, root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == [1]
    assert got == _full_scan_answers(palace, qs, monkeypatch)


def test_a_missing_header_is_refused(tmp_path, monkeypatch):
    rng = np.random.default_rng(8)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    os.remove(os.path.join(_snapshot_dir(root), "header.json"))
    calls = _count_full_loads(monkeypatch)
    qs = _queries(rng)
    backend, col = _open(palace, root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == [1]
    assert got == _full_scan_answers(palace, qs, monkeypatch)


def test_without_the_environment_variable_nothing_is_written(tmp_path, monkeypatch):
    rng = np.random.default_rng(9)
    backend, col = _open(tmp_path / "p", None, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    assert not (tmp_path / "snap").exists()
    assert "snap" not in os.listdir(tmp_path)


def test_a_write_that_moves_a_dimension_peak_is_rebuilt_not_replayed(tmp_path, monkeypatch):
    """The int8 scale comes from the peak of every row; a snapshot start must rank exactly like a full scan,
    so a commit that could change that scale sends the next start to the full scan."""
    rng = np.random.default_rng(10)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    for victim in ("new-larger-row", "delete-the-peak-holder"):
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(palace, ignore_errors=True)
        backend, col = _open(palace, root, monkeypatch)
        _fill(col, rng, 300)
        col.query(query_embeddings=[_vec(rng)], n_results=1)
        if victim == "new-larger-row":
            col.add(
                ids=["big"], documents=["b"], metadatas=[{"wing": "w0"}], embeddings=[[3.5] * DIM]
            )
        else:
            col.delete(ids=["d0"])
        backend.close()
        calls = _count_full_loads(monkeypatch)
        qs = _queries(rng)
        backend, col = _open(palace, root, monkeypatch)
        got = _answers(col, qs)
        backend.close()
        assert calls == [1], victim
        assert got == _full_scan_answers(palace, qs, monkeypatch), victim


def test_a_cache_whose_scale_went_stale_is_not_saved_as_a_new_base(tmp_path, monkeypatch):
    monkeypatch.setattr(snap, "REBASE_ENTRIES", 1)
    rng = np.random.default_rng(11)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    before = sorted(os.listdir(os.path.dirname(_snapshot_dir(root))))
    col.add(
        ids=["big"], documents=["b"], metadatas=[{"wing": "w0"}], embeddings=[[3.4] * DIM]
    )  # moves a peak (fits the margin)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    assert (
        sorted(os.listdir(os.path.dirname(_snapshot_dir(root)))) == before
    )  # no new base from the stale-scale cache
    backend.close()


def test_the_snapshot_is_mapped_read_only_and_the_first_write_moves_to_a_working_file(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(12)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    backend, col = _open(palace, root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    backend.close()
    snapshot_files = {
        name: os.path.getsize(os.path.join(_snapshot_dir(root), name))
        for name in os.listdir(_snapshot_dir(root))
        if not name.startswith("journal")
    }
    backend, col = _open(palace, root, monkeypatch)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    mat = next(iter(col._handle._vector_cache.values()))[1]
    assert not (
        mat.base if isinstance(mat.base, np.ndarray) else mat
    ).flags.writeable  # read-only map
    assert not [f for f in os.listdir(_snapshot_dir(root)) if f.startswith("work-")]
    _fill(col, rng, 5, start=900)  # first own write: patched through a working copy
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    mat = next(iter(col._handle._vector_cache.values()))[1]
    assert (mat.base if isinstance(mat.base, np.ndarray) else mat).flags.writeable
    works = [f for f in os.listdir(_snapshot_dir(root)) if f.startswith("work-")]
    assert len(works) == 1
    backend.close()
    after = {
        name: os.path.getsize(os.path.join(_snapshot_dir(root), name))
        for name in os.listdir(_snapshot_dir(root))
        if not name.startswith(("journal", "work-"))
    }
    assert after == snapshot_files  # the snapshot files were not touched (CRCs stay valid)
    qs = _queries(rng)
    calls = _count_full_loads(monkeypatch)
    backend, col = _open(palace, root, monkeypatch)
    got = _answers(col, qs)
    backend.close()
    assert calls == []  # still usable after the write
    assert got == _full_scan_answers(palace, qs, monkeypatch)
    # Replaying the journaled write made this process its own working copy. The previous one (same process here,
    # so still mapped, which Windows will not delete) may linger; a fresh process removes it on load.
    assert len([f for f in os.listdir(_snapshot_dir(root)) if f.startswith("work-")]) <= 2


def test_a_new_base_does_not_leave_a_working_copy_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(snap, "REBASE_ENTRIES", 1)
    rng = np.random.default_rng(13)
    root = tmp_path / "snap"
    backend, col = _open(tmp_path / "p", root, monkeypatch)
    _fill(col, rng, 300)
    col.query(query_embeddings=[_vec(rng)], n_results=1)
    for i in range(4):
        _fill(col, rng, 3, start=1000 + i * 10)
        col.query(
            query_embeddings=[_vec(rng)], n_results=1
        )  # journal is long: fold into a new base
    backend.close()
    base = os.path.dirname(_snapshot_dir(root))
    dirs = [d for d in os.listdir(base) if d.startswith("snap-")]
    works = [f for d in dirs for f in os.listdir(os.path.join(base, d)) if f.startswith("work-")]
    assert len(dirs) <= 2 and len(works) <= 1


def test_a_running_cache_follows_another_process_through_the_change_log(tmp_path, monkeypatch):
    """Another connection (a daemon, a CLI) commits: the live cache patches from the log instead of reloading."""
    rng = np.random.default_rng(16)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    hub, hub_col = _open(palace, root, monkeypatch)
    _fill(hub_col, rng, 300)
    hub_col.query(query_embeddings=[_vec(rng)], n_results=1)
    calls = _count_full_loads(monkeypatch)
    other, other_col = _open(palace, root, monkeypatch)  # a second connection = another writer
    _fill(other_col, rng, 6, start=800)
    other_col.delete(ids=["d10", "d11"])
    other_col.update(ids=["d12"], embeddings=[_vec(rng)], metadatas=[{"wing": "elsewhere"}])
    qs = _queries(rng)
    got = _answers(hub_col, qs)
    moved = hub_col.query(query_embeddings=[_vec(rng)], n_results=300, where={"wing": "elsewhere"})
    assert calls == []  # no reload of the matrix
    assert moved.ids[0] == ["d12"]
    assert not any(i in ("d10", "d11") for ids, _, _ in got for i in ids)
    other.close()
    hub.close()
    assert got == _full_scan_answers(palace, qs, monkeypatch)


def test_a_live_cache_reloads_when_the_triggers_vanish_under_it(tmp_path, monkeypatch):
    rng = np.random.default_rng(17)
    root = tmp_path / "snap"
    palace = tmp_path / "p"
    hub, hub_col = _open(palace, root, monkeypatch)
    _fill(hub_col, rng, 300)
    hub_col.query(query_embeddings=[_vec(rng)], n_results=1)
    conn = _raw(palace)
    for name in snap.TRIGGER_SQL:
        conn.execute(f"DROP TRIGGER {name}")
    conn.execute("DELETE FROM documents WHERE id IN ('d20', 'd21')")  # unlogged
    conn.commit()
    conn.close()
    qs = _queries(rng)
    got = _answers(hub_col, qs)
    hub.close()
    assert not any(i in ("d20", "d21") for ids, _, _ in got for i in ids)
    assert got == _full_scan_answers(palace, qs, monkeypatch)


def test_a_read_only_open_does_not_install_triggers_but_hub_startup_does(tmp_path, monkeypatch):
    """Searches open the palace read-only and cannot create the triggers; a writable hub installs them at startup."""
    import json as _json
    import sqlite3 as _sqlite3

    rng = np.random.default_rng(18)
    palace = tmp_path / "p"
    backend, col = _open(palace, None, monkeypatch)  # a database that has never seen the triggers
    _fill(col, rng, 120)
    backend.close()

    def objects():
        c = _sqlite3.connect(str(palace / "sqlite_exact.sqlite3"))
        try:
            return {
                r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE name LIKE 'mp_%'")
            }
        finally:
            c.close()

    monkeypatch.setenv(snap.SNAPSHOT_DIR_ENV, str(tmp_path / "snap"))
    ro = SQLiteExactBackend()
    ro.get_collection(str(palace), COLL, options={"read_only": True}).query(
        query_embeddings=[_vec(rng)], n_results=1
    )
    ro.close()
    assert (
        objects() == set()
    )  # read-only handle: no triggers, no snapshot (old behaviour, still correct)
    assert not (tmp_path / "snap").exists()

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "config.json").write_text(
        _json.dumps({"backend": "sqlite_exact", "palace_path": str(palace)})
    )
    monkeypatch.setenv("MEMPALACE_CONFIG_DIR", str(cfg))
    from mempalace import mcp_server as server
    from mempalace.config import MempalaceConfig

    monkeypatch.setenv("MEMPALACE_BACKEND", "sqlite_exact")
    monkeypatch.setattr(
        server, "_config", MempalaceConfig(config_dir=str(cfg), palace_path=str(palace))
    )
    server._ensure_snapshot_triggers_at_start()
    assert {"mp_snapshot_changes", "mp_snap1_ins", "mp_snap1_del", "mp_snap1_upd"} <= objects()
