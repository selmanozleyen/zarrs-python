"""zarrs-python vindex benchmark driver.

Primary case (per the feature target): chunk_size=1, fully random rows into a
sharded CSR store. Compares the three ways of gathering CSR rows:

  A. anndata-fancy    csr[rows] -> data[as_np_indptr] scattered fancy index
                      -> zarrs DiscontiguousArrayError -> PYTHON FALLBACK  (slow baseline)
  B. slices-coalesce  split flat gather into contiguous runs, one slice read each
                      -> zarrs Rust fast path. Mirrors annbatch _fetch_data_sparse;
                      at chunk_size=1 random rows this DEGENERATES to N single-row reads.
  C. native-vindex    data[gather_idx] scattered gather served natively in Rust
                      (the feature). On baseline zarrs it currently falls back.

Metrics per method: wall-clock (median), samples/sec, correctness vs scipy,
python-fallback count, and engine-independent read amplification (chunks/shards).
"""

from __future__ import annotations

import asyncio
import functools
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import zarr
import zarr.core.indexing
from zarr.core.buffer import default_buffer_prototype

from _metrics import Amplification, amplification, count_fallbacks, flat_gather_index

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})


@dataclass
class MethodResult:
    method: str
    seconds_median: float
    seconds_min: float
    seconds_std: float
    samples_per_s: float
    correct: bool
    fallbacks: int
    amp: Amplification | None = None
    error: str | None = None


@dataclass
class BenchConfig:
    n_rows: int = 256          # rows per batch (chunk_size=1 => all independent)
    repeats: int = 25
    seed: int = 0
    pattern: str = "random"    # random | contiguous | clustered | duplicate


def _select_rows(n_obs: int, cfg: BenchConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    if cfg.pattern == "random":
        return np.sort(rng.choice(n_obs, size=cfg.n_rows, replace=False))
    if cfg.pattern == "contiguous":
        start = rng.integers(0, n_obs - cfg.n_rows)
        return np.arange(start, start + cfg.n_rows)
    if cfg.pattern == "clustered":  # a few contiguous blocks
        nblk = max(1, cfg.n_rows // 32)
        starts = np.sort(rng.choice(n_obs - 32, size=nblk, replace=False))
        return np.sort(np.concatenate([np.arange(s, s + cfg.n_rows // nblk) for s in starts]))
    if cfg.pattern == "duplicate":  # random rows WITH repeats (must be handled)
        return np.sort(rng.integers(0, n_obs, size=cfg.n_rows))
    raise ValueError(cfg.pattern)


def _timeit(fn, repeats: int):
    import gc

    fn()  # warm
    gc_was = gc.isenabled()
    gc.disable()
    times = []
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    finally:
        if gc_was:
            gc.enable()
    a = np.asarray(times)
    return float(np.median(a)), float(a.min()), float(a.std())


def _local_indptr(indptr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    lens = indptr[rows + 1] - indptr[rows]
    out = np.empty(len(rows) + 1, dtype=np.int64)
    out[0] = 0
    np.cumsum(lens, out=out[1:])
    return out


def _rebuild_csr(out_d, out_i, indptr, rows, n_var):
    """Assemble the gathered data/indices buffers into the CSR row submatrix."""
    return sp.csr_matrix((out_d, out_i, _local_indptr(indptr, rows)), shape=(len(rows), n_var))


@functools.cache
def _zarr_le_316() -> bool:
    from importlib.metadata import version

    from packaging.version import Version

    return Version(version("zarr")) <= Version("3.1.6")


def _chunk_grid(arr_async):
    """chunk_grid accessor matching annbatch's version guard (renamed in zarr 3.1.7)."""
    return arr_async.metadata.chunk_grid if _zarr_le_316() else arr_async._chunk_grid


def run(store_path: str, X: sp.csr_matrix | None, cfg: BenchConfig) -> list[MethodResult]:
    """Benchmark the three CSR-row-gather methods.

    If ``X`` (in-memory scipy CSR) is given, correctness is checked against it.
    If ``X is None`` (e.g. terabyte-scale tahoe on Lustre), correctness is checked
    by cross-method agreement (all methods must return the identical submatrix).
    """
    import anndata as ad

    g = zarr.open_group(store_path, mode="r")["X"]
    data_arr = g["data"]
    indices_arr = g["indices"]
    indptr = g["indptr"][...]
    n_obs = len(indptr) - 1
    n_var = int(g.attrs["shape"][1]) if "shape" in g.attrs else (X.shape[1] if X is not None else 0)

    rows = _select_rows(n_obs, cfg)
    truth = X[rows] if X is not None else None
    gather_idx = flat_gather_index(indptr, rows)
    lil = _local_indptr(indptr, rows)

    chunk_len = int(data_arr.chunks[0])
    shard_len = int(data_arr.shards[0]) if data_arr.shards else None
    amp = amplification(gather_idx, int(data_arr.shape[0]), chunk_len, shard_len)

    # COLD first-touch: the ONLY truly-cold read is the first access to this store on a fresh
    # node (Lustre client cache cannot be dropped without root). Time the native gather here,
    # before any method warms the data; everything after this is warm + same-rows for all methods.
    with count_fallbacks() as _fb:
        _t0 = time.perf_counter()
        _ = data_arr.get_coordinate_selection(gather_idx)
        _cold_ms = (time.perf_counter() - _t0) * 1e3
    print(f"[cold] native first-touch gather (data array, fresh node): {_cold_ms:.1f} ms  "
          f"fallbacks={_fb[0]}  chunks_touched={amp.chunks_touched} shards_touched={amp.shards_touched}")
    print("[cold] (only this first read is truly cold; the warm table below is same-rows, all methods)\n")

    results: list[MethodResult] = []
    d_async = data_arr._async_array
    i_async = indices_arr._async_array
    csr_ds = ad.io.sparse_dataset(g)

    # Every timed closure goes from `rows` -> CSR submatrix, so per-batch index
    # construction (the O(n_rows) work that is the whole point at large batch)
    # is timed uniformly, not hoisted out.

    # A. anndata's natural path: csr[rows] -> data[as_np_indptr] scattered gather.
    #    Baseline: falls back to python-zarr. With native vindex: served in Rust.
    def m_anndata():
        return csr_ds[rows]

    results.append(_measure("A.anndata[rows]", m_anndata, truth, cfg, amp))

    # B. annbatch MultiBasicIndexer: coalesce rows into contiguous runs, bundle
    #    into ONE _get_selection per array (faithful to _fetch_data_sparse).
    def m_annbatch():
        gi = flat_gather_index(indptr, rows)
        slices = [slice(s, e) for s, e in _contiguous_runs(gi)]
        out_d = np.empty(gi.size, dtype=data_arr.dtype)
        out_i = np.empty(gi.size, dtype=indices_arr.dtype)
        asyncio.run(_read_multibasic(d_async, i_async, slices, out_d, out_i))
        return _rebuild_csr(out_d, out_i, indptr, rows, n_var)

    results.append(_measure("B.annbatch-multibasic", m_annbatch, truth, cfg, amp))

    # C. native coordinate gather over the flat arrays: one int array per array
    #    to Rust, no run coalescing. This is the primitive the feature adds.
    def m_native():
        gi = flat_gather_index(indptr, rows)
        d = data_arr.get_coordinate_selection(gi)
        i = indices_arr.get_coordinate_selection(gi)
        return _rebuild_csr(d, i, indptr, rows, n_var)

    results.append(_measure("C.native-vindex", m_native, truth, cfg, amp))

    # C2. native coordinate gather but reading data+indices CONCURRENTLY
    #     (asyncio.gather, like annbatch) instead of sequentially. Isolates the
    #     concurrency lever: C2 vs B compares the vindex primitive vs annbatch's
    #     slice-coalescing with the SAME I/O-overlap structure. This is what an
    #     async-aware anndata get_compressed_vectors would do natively.
    def m_native_concurrent():
        gi = flat_gather_index(indptr, rows)
        out_d = np.empty(gi.size, dtype=data_arr.dtype)
        out_i = np.empty(gi.size, dtype=indices_arr.dtype)
        asyncio.run(_read_coords_concurrent(d_async, i_async, gi, out_d, out_i))
        return _rebuild_csr(out_d, out_i, indptr, rows, n_var)

    results.append(_measure("C2.native-concurrent", m_native_concurrent, truth, cfg, amp))

    # No in-memory ground truth (huge on-Lustre data): verify by cross-method
    # agreement -- every method must return the identical submatrix.
    if truth is None:
        ref = None
        for name, fn in (("A", m_anndata), ("B", m_annbatch), ("C.", m_native), ("C2", m_native_concurrent)):
            out = fn()
            if ref is None:
                ref = out
            else:
                for r in results:
                    if r.method.startswith(name):
                        r.correct = _same(out, ref)
        for r in results:
            if r.method.startswith("A"):
                r.correct = True  # A defines the reference
    return results


def _make_multibasic(arr_async, slices):
    from annbatch.utils import MultiBasicIndexer

    meta = arr_async.metadata
    cg = _chunk_grid(arr_async)  # hoist out of the per-slice comprehension
    return MultiBasicIndexer(
        [zarr.core.indexing.BasicIndexer((sl,), shape=meta.shape, chunk_grid=cg) for sl in slices]
    )


async def _read_multibasic(d_async, i_async, slices, out_d, out_i):
    proto = default_buffer_prototype()
    idx_d = _make_multibasic(d_async, slices)
    idx_i = _make_multibasic(i_async, slices)
    await asyncio.gather(
        d_async._get_selection(idx_d, prototype=proto, out=proto.nd_buffer(out_d)),
        i_async._get_selection(idx_i, prototype=proto, out=proto.nd_buffer(out_i)),
    )


def _coord_indexer(arr_async, gather_idx):
    return zarr.core.indexing.CoordinateIndexer(
        (gather_idx,), arr_async.metadata.shape, _chunk_grid(arr_async)
    )


async def _read_coords_concurrent(d_async, i_async, gather_idx, out_d, out_i):
    """Native coordinate gather of data+indices CONCURRENTLY (I/O overlap)."""
    proto = default_buffer_prototype()
    await asyncio.gather(
        d_async._get_selection(_coord_indexer(d_async, gather_idx), prototype=proto, out=proto.nd_buffer(out_d)),
        i_async._get_selection(_coord_indexer(i_async, gather_idx), prototype=proto, out=proto.nd_buffer(out_i)),
    )


def _contiguous_runs(idx: np.ndarray) -> list[tuple[int, int]]:
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    parts = np.split(idx, breaks)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts]


def _measure(name, fn, truth, cfg: BenchConfig, amp) -> MethodResult:
    try:
        with count_fallbacks() as fb:
            got = fn()
        # truth is None for huge on-disk data -> correctness set later by cross-method agreement.
        correct = _same(got, truth) if truth is not None else False
        med, mn, std = _timeit(fn, cfg.repeats)
        return MethodResult(
            method=name,
            seconds_median=med,
            seconds_min=mn,
            seconds_std=std,
            samples_per_s=cfg.n_rows / med if med else float("inf"),
            correct=correct,
            fallbacks=fb[0],
            amp=amp,
        )
    except Exception as e:  # noqa: BLE001
        return MethodResult(name, float("nan"), float("nan"), float("nan"), 0.0, False, -1, amp, error=f"{type(e).__name__}: {e}")


def _same(got, truth) -> bool:
    """Exact equality: a gather does no arithmetic, so data must be bit-identical."""
    g = got.tocsr() if sp.issparse(got) else got
    t = truth.tocsr()
    g.sort_indices(); t.sort_indices()
    return (
        g.shape == t.shape
        and np.array_equal(g.indptr, t.indptr)
        and np.array_equal(g.indices, t.indices)
        and np.array_equal(g.data, t.data)
    )


def format_table(results: list[MethodResult]) -> str:
    lines = [
        f"{'method':22} {'ms(med)':>9} {'ms(min)':>9} {'±ms':>7} {'samp/s':>9} "
        f"{'ok':>3} {'fb':>3} {'chunks':>7} {'chunkAmp':>9} {'shards':>7} {'shardAmp':>9}",
        "-" * 108,
    ]
    for r in results:
        a = r.amp
        if r.error:
            lines.append(f"{r.method:22} ERROR {r.error}")
            continue
        lines.append(
            f"{r.method:22} {r.seconds_median*1e3:9.2f} {r.seconds_min*1e3:9.2f} "
            f"{r.seconds_std*1e3:7.2f} {r.samples_per_s:9.0f} "
            f"{'Y' if r.correct else 'N':>3} {r.fallbacks:3d} "
            f"{a.chunks_touched:7d} {a.chunk_amplification:9.1f} "
            f"{(a.shards_touched or 0):7d} {(a.shard_amplification or 0):9.1f}"
        )
    return "\n".join(lines)
