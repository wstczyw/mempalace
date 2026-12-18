# i8scan (optional)

Borrowing Rust scan for sqlite_exact's int8 vector cache: `approx_cosine_distances(mat, q_scaled, norms, qnorm, out, threads)`.
It never owns the matrix, so row patches and file-mapped caches keep working and nothing reloads.
Measured on 722k x 384: numpy 113 ms -> 34 ms (1 thread) / 9.5 ms (4 threads), same top-50.

Build (portable: drop `target-cpu=native`): `RUSTFLAGS="-C target-cpu=x86-64-v3" maturin build --release -i <python>`.
Install into the same environment as mempalace (mempalace drops PYTHONPATH entries from sys.path), or copy the
built `i8scan*.pyd` next to `mempalace/__init__.py`. `MEMPALACE_I8SCAN_THREADS=0` forces the numpy path (default 2).
