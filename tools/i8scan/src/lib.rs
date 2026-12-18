//! cos-distance of one query against an int8 matrix with per-dimension scale; borrows the caller's buffers (no ownership,
//! no copy, nothing to reload when rows are patched or appended), so it fits sqlite_exact's incremental cache.
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

fn row_dot(row: &[i8], q: &[f32]) -> f32 {
    // four independent accumulators let the compiler vectorise the int8 -> f32 widening
    let mut acc = [0f32; 8];
    let chunks = row.len() / 8;
    for c in 0..chunks {
        let r = &row[c * 8..c * 8 + 8];
        let s = &q[c * 8..c * 8 + 8];
        for k in 0..8 {
            acc[k] += r[k] as f32 * s[k];
        }
    }
    let mut t: f32 = acc.iter().sum();
    for k in chunks * 8..row.len() {
        t += row[k] as f32 * q[k];
    }
    t
}

/// out[i] = 1 - dot(mat[i], q_scaled) / (norms[i] * qnorm)   (NaN -> 1.0, norm 0 -> 1.0 like the numpy path)
#[pyfunction]
fn approx_cosine_distances(
    py: Python<'_>,
    mat: PyReadonlyArray2<i8>,
    q_scaled: PyReadonlyArray1<f32>,
    norms: PyReadonlyArray1<f32>,
    qnorm: f32,
    mut out: PyReadwriteArray1<f32>,
    threads: usize,
) -> PyResult<()> {
    let m = mat.as_slice()?;
    let q = q_scaled.as_slice()?;
    let nr = norms.as_slice()?;
    let o = out.as_slice_mut()?;
    let dim = q.len();
    let n = o.len();
    if m.len() != n * dim || nr.len() < n {
        return Err(pyo3::exceptions::PyValueError::new_err("shape mismatch"));
    }
    py.detach(|| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build().unwrap();
        pool.install(|| {
            o.par_chunks_mut(4096).enumerate().for_each(|(ci, chunk)| {
                let base = ci * 4096;
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let i = base + j;
                    let dot = row_dot(&m[i * dim..(i + 1) * dim], q);
                    let den = nr[i] * qnorm;
                    let cos = if den > 0.0 { dot / den } else { 0.0 };
                    let d = 1.0 - cos;
                    *slot = if d.is_nan() { 1.0 } else { d };
                }
            });
        });
    });
    Ok(())
}

#[pymodule]
fn i8scan(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(approx_cosine_distances, m)?)?;
    Ok(())
}
