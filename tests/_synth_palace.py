"""Synthetic sqlite_exact palace for the status fast-path tests and bench.

Real palaces hold ~700k drawers; this builds the same table shape (locus
columns, locus index, a few dozen registry/sentinel rows) at any size.
"""

import json
import os
import random
import sqlite3

from mempalace.backends import PalaceRef
from mempalace.backends.sqlite_exact import SQLiteExactBackend

COLLECTION = "mempalace_drawers"
WINGS = ["wing_a", "wing_b", "wing_c", "wing_d", "wing_e"]
ROOMS = ["room_1", "room_2", "room_3", "_registry", "general"]


def build(palace_dir, n_drawers=20000, n_reg=24, seed=7, pad=0):
    """Create the palace; return the number of non-bookkeeping rows."""
    backend = SQLiteExactBackend()
    ref = PalaceRef(id=str(palace_dir), local_path=str(palace_dir))
    col = backend.get_collection(palace=ref, collection_name=COLLECTION, create=True)
    col.add(ids=["seed"], documents=["seed"], metadatas=[{"wing": "wing_a", "room": "room_1"}],
            embeddings=[[0.1, 0.2]])
    backend.close()
    rnd = random.Random(seed)
    blob = b"\x00" * 8
    doc = "x" * pad
    rows = []
    for i in range(n_drawers):
        meta = {"wing": rnd.choice(WINGS), "room": rnd.choice(ROOMS), "hall": "h", "source_file": f"/s/{i % 977}.md", "filed_at": f"2026-01-{i % 28 + 1:02d}"}
        if i % 997 == 0:  # legacy rows with no wing/room
            meta.pop("wing", None)
        if i % 1499 == 0:
            meta.pop("room", None)
        rows.append((1, f"drawer_{i:08d}", doc, json.dumps(meta, sort_keys=True), blob, 2, "t", "t"))
    for i in range(n_reg):
        wing, room = rnd.choice(WINGS), rnd.choice(ROOMS)
        if i % 2:
            rid = f"_reg_{i:040x}"
            meta = {"wing": wing, "room": room, "ingest_mode": "registry"}
        else:
            rid = f"sentinel_{wing}_{i:024x}"
            meta = {"wing": wing, "room": room, "is_sentinel": True}
        rows.append((1, rid, "[registry]", json.dumps(meta, sort_keys=True), blob, 2, "t", "t"))
    conn = sqlite3.connect(os.path.join(str(palace_dir), "sqlite_exact.sqlite3"))
    with conn:
        conn.executemany(
            "INSERT INTO documents(collection_id,id,document,metadata_json,embedding,dim,created_at,updated_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
    conn.close()
    return n_drawers + 1


def legacy_counts(palace_path, collection_name=COLLECTION):
    """The pre-change tally: json_extract filter on every row (the oracle)."""
    conn = sqlite3.connect(os.path.join(palace_path, "sqlite_exact.sqlite3"))
    try:
        cid = conn.execute("SELECT id FROM collections WHERE name=?", (collection_name,)).fetchone()[0]
        nb = (
            "COALESCE(json_extract(metadata_json, '$.ingest_mode'), '') != 'registry'"
            " AND COALESCE(json_extract(metadata_json, '$.is_sentinel'), 0) NOT IN (1, 'true', 'True', '1')"
        )
        total = conn.execute(f"SELECT COUNT(*) FROM documents WHERE collection_id=? AND {nb}", (cid,)).fetchone()[0]
        out = {}
        for w, r, n in conn.execute(
            f"SELECT wing, room, COUNT(*) FROM documents WHERE collection_id=? AND {nb} GROUP BY 1,2", (cid,)
        ):
            out.setdefault("?" if w is None else str(w), {})["?" if r is None else str(r)] = n
        return total, out
    finally:
        conn.close()
