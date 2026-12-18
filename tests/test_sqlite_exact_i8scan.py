"""The optional Rust scan must agree with the numpy path."""

import numpy as np
import pytest

import mempalace.backends.sqlite_exact as se

native = se._i8scan()
pytestmark = pytest.mark.skipif(native is None, reason="i8scan extension not installed")


def test_rust_scan_matches_numpy_scan(monkeypatch):
    rng = np.random.default_rng(7)
    mat = rng.integers(-127, 128, size=(5000, 384), dtype=np.int8)
    norms = rng.uniform(0.5, 2.0, size=5000).astype(np.float32)
    scale = rng.uniform(0.001, 0.02, size=384).astype(np.float32)
    q = rng.normal(size=384).astype(np.float32)
    fast = se._approx_cosine_distances(mat, q, norms, scale)
    monkeypatch.setattr(se, "_I8SCAN", None)
    slow = se._approx_cosine_distances(mat, q, norms, scale)
    assert np.abs(fast - slow).max() < 1e-4
    assert set(np.argsort(fast)[:50]) == set(np.argsort(slow)[:50])


def test_zero_norm_rows_do_not_produce_nan():
    mat = np.zeros((10, 384), dtype=np.int8)
    d = se._approx_cosine_distances(mat, np.ones(384, np.float32), np.zeros(10, np.float32), np.ones(384, np.float32))
    assert np.isfinite(d).all()
