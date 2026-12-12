"""Card 1727: mempalace_status on a big sqlite_exact/rust_exact palace.

Fix 1: count by wing/room index, subtract registry rows by id prefix.
Fix 2: the slow count runs outside _HTTP_REQUEST_LOCK.
Fix 3: cache key is PRAGMA data_version, not a 5 s TTL.
"""

import sqlite3
import threading
import time

import pytest
from _mcp_server_helpers import _patch_mcp_server
from _synth_palace import COLLECTION, build, legacy_counts

from mempalace import mcp_server as mcp
from mempalace.backends import sqlite_exact


@pytest.fixture
def synth(palace_path):
    build(palace_path, n_drawers=6000, n_reg=24)
    yield palace_path
    sqlite_exact.close_data_version_connections()


# ── Fix 1 ───────────────────────────────────────────────────────────────


def test_counts_equal_legacy_per_wing_room(synth):
    assert sqlite_exact.sqlite_wing_room_counts(synth, COLLECTION) == legacy_counts(synth)


def test_counts_drop_groups_that_only_held_registry_rows(synth):
    conn = sqlite3.connect(f"{synth}/sqlite_exact.sqlite3")
    with conn:
        meta = '{"wing":"only_reg","room":"r","ingest_mode":"registry"}'
        conn.execute(
            "INSERT INTO documents(collection_id,id,document,metadata_json,embedding,dim,created_at,updated_at)"
            " VALUES (1,'_reg_zz','x',?,x'00',1,'t','t')",
            (meta,),
        )
    conn.close()
    total, wr = sqlite_exact.sqlite_wing_room_counts(synth, COLLECTION)
    assert "only_reg" not in wr
    assert (total, wr) == legacy_counts(synth)


def test_counts_never_json_extract_per_row(synth, monkeypatch):
    seen = []
    real = sqlite3.connect

    def spy(*a, **kw):
        c = real(*a, **kw)
        c.set_trace_callback(seen.append)
        return c

    class _Proxy:
        def __getattr__(self, name):
            return getattr(sqlite3, name)

        connect = staticmethod(spy)

    monkeypatch.setattr(sqlite_exact, "sqlite3", _Proxy())
    sqlite_exact.sqlite_wing_room_counts(synth, COLLECTION)
    selects = [s for s in seen if s.lstrip().upper().startswith("SELECT")]
    assert selects
    assert not [s for s in selects if "json_extract" in s], selects
    conn = real(f"{synth}/sqlite_exact.sqlite3")
    for s in selects:
        plan = " ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + s))
        assert "SCAN documents USING COVERING INDEX" in plan or "SCAN documents" not in plan, plan
    conn.close()


# ── Fix 3 ───────────────────────────────────────────────────────────────


@pytest.fixture
def server(synth, monkeypatch, config, kg):
    _patch_mcp_server(monkeypatch, config, kg)
    monkeypatch.setattr(mcp, "_selected_backend_name", lambda: "rust_exact")
    assert mcp._config.collection_name == COLLECTION
    return synth


def _spy_count(monkeypatch, delay=0.0):
    calls = []
    real = sqlite_exact.sqlite_wing_room_counts

    def spy(*a, **kw):
        calls.append(1)
        if delay:
            time.sleep(delay)
        return real(*a, **kw)

    monkeypatch.setattr(sqlite_exact, "sqlite_wing_room_counts", spy)
    return calls


def test_taxonomy_cache_survives_ttl_until_a_commit(server, monkeypatch):
    calls = _spy_count(monkeypatch)
    first = mcp._sqlite_taxonomy()
    monkeypatch.setattr(mcp, "_taxonomy_cache_time", 0.0)  # TTL long gone
    monkeypatch.setattr(mcp, "_TAXONOMY_CACHE_TTL", 0.0)
    assert mcp._sqlite_taxonomy() == first
    assert len(calls) == 1


def test_taxonomy_recounts_after_a_peer_commit_inside_ttl(server, monkeypatch):
    calls = _spy_count(monkeypatch)
    total, _ = mcp._sqlite_taxonomy()
    peer = sqlite3.connect(f"{server}/sqlite_exact.sqlite3")
    with peer:
        peer.execute(
            "INSERT INTO documents(collection_id,id,document,metadata_json,embedding,dim,created_at,updated_at)"
            " VALUES (1,'drawer_new','x','{\"wing\":\"wing_a\",\"room\":\"room_1\"}',x'00',1,'t','t')"
        )
    peer.close()
    total2, _ = mcp._sqlite_taxonomy()
    assert total2 == total + 1
    assert len(calls) == 2


# ── Fix 2 ───────────────────────────────────────────────────────────────


def _call(name):
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name}}


def test_status_count_does_not_queue_search_behind_a_writer(server, monkeypatch):
    """status (slow count) + a queued writer must not stall a later read."""
    _spy_count(monkeypatch, delay=1.0)

    def fake_handle(request):
        name = request["params"]["name"]
        if name == "mempalace_status":
            mcp._sqlite_taxonomy()
        return {"jsonrpc": "2.0", "id": 1, "result": {}}

    monkeypatch.setattr(mcp, "handle_request", fake_handle)
    lat = {}

    def run(name, key):
        t = time.monotonic()
        mcp._http_dispatch(_call(name))
        lat[key] = time.monotonic() - t

    t1 = threading.Thread(target=run, args=("mempalace_status", "status"))
    t2 = threading.Thread(target=run, args=("mempalace_add_drawer", "write"))
    t3 = threading.Thread(target=run, args=("mempalace_search", "search"))
    t1.start()
    time.sleep(0.2)
    t2.start()
    time.sleep(0.2)
    t3.start()
    for t in (t1, t2, t3):
        t.join(10)
    print("latency", lat)
    assert lat["search"] < 0.5, lat
    assert lat["write"] < 0.5, lat


def test_data_version_releases_the_connection_when_the_file_is_gone(synth, monkeypatch):
    assert sqlite_exact.sqlite_data_version(synth) is not None
    assert sqlite_exact._DATA_VERSION_CONNS

    def gone(_path):
        raise FileNotFoundError

    monkeypatch.setattr(sqlite_exact.os, "stat", gone)
    assert sqlite_exact.sqlite_data_version(synth) is None
    assert not sqlite_exact._DATA_VERSION_CONNS
