"""Time the old and new wing/room tally on a synthetic sqlite_exact palace.

    python scripts/bench_status_fast.py [n_drawers] [n_reg]
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from _synth_palace import COLLECTION, build, legacy_counts  # noqa: E402

from mempalace.backends.sqlite_exact import sqlite_wing_room_counts  # noqa: E402


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return time.perf_counter() - t, out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    reg = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    d = tempfile.mkdtemp()
    t0 = time.perf_counter()
    build(d, n_drawers=n, n_reg=reg, pad=300)
    print(f"built {n}+{reg} rows in {time.perf_counter() - t0:.1f}s, db {os.path.getsize(os.path.join(d, 'sqlite_exact.sqlite3')) / 1e6:.0f} MB")
    for i in range(3):
        old_t, old = timed(legacy_counts, d)
        new_t, new = timed(sqlite_wing_room_counts, d, COLLECTION)
        print(f"run {i}: old {old_t * 1000:.0f} ms  new {new_t * 1000:.0f} ms  equal={old == new}")
