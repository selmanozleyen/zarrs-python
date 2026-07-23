"""Native 1-D vectorized (coordinate) indexing is served in Rust, not the fallback.

These tests assert two things for scattered integer selections on 1-D arrays (the
CSR ``data``/``indices`` gather that annbatch/anndata perform for random rows):

1. correctness vs. numpy advanced indexing, and
2. that the read did NOT fall back to python-zarr -- every python-zarr fallback goes
   through ``BatchedCodecPipeline.read``, so we count calls to it.

Coordinate WRITES are intentionally routed to the fallback (native is read-only for
now); that path is asserted here too.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore


@contextlib.contextmanager
def _count_fallbacks(*, writes: bool = False) -> Iterator[list[int]]:
    """Count python-zarr fallbacks inside the block.

    Every fallback out of the zarrs Rust pipeline goes through
    ``zarr.core.codec_pipeline.BatchedCodecPipeline``. Patching its ``read`` (and,
    when ``writes=True``, ``write``) and counting calls proves whether a given
    operation was served natively (count 0) or fell back. Yields a single-element
    list whose ``[0]`` is the number of fallbacks observed.
    """
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    counter = [0]
    orig_read = BatchedCodecPipeline.read
    orig_write = BatchedCodecPipeline.write

    async def counting_read(self, *args, **kwargs):
        counter[0] += 1
        return await orig_read(self, *args, **kwargs)

    async def counting_write(self, *args, **kwargs):
        counter[0] += 1
        return await orig_write(self, *args, **kwargs)

    BatchedCodecPipeline.read = counting_read
    if writes:
        BatchedCodecPipeline.write = counting_write
    try:
        yield counter
    finally:
        BatchedCodecPipeline.read = orig_read
        if writes:
            BatchedCodecPipeline.write = orig_write


# These tests exercise reads and one write; count both.
count_fallbacks = functools.partial(_count_fallbacks, writes=True)


def _make_1d(tmp_path, *, sharded: bool, n: int = 10_000, chunk: int = 64, shard: int = 512):
    store = LocalStore(str(tmp_path / "a.zarr"))
    kwargs = {"shape": (n,), "chunks": (chunk,), "dtype": "float32"}
    if sharded:
        kwargs["shards"] = (shard,)
    arr = zarr.create_array(store=store, **kwargs)
    data = np.arange(n, dtype="float32")
    arr[:] = data
    return arr, data


@pytest.mark.parametrize("sharded", [False, True], ids=["unsharded", "sharded"])
def test_scattered_read_is_native_and_correct(tmp_path, sharded):
    arr, data = _make_1d(tmp_path, sharded=sharded)
    idx = np.array([5, 15, 25, 45, 95, 4000, 9999, 37], dtype=np.int64)  # non-contiguous

    with count_fallbacks() as fb:
        got = arr.get_coordinate_selection(idx)

    np.testing.assert_array_equal(got, data[idx])
    assert fb[0] == 0, "scattered 1-D read fell back to python-zarr instead of native Rust"


@pytest.mark.parametrize("sharded", [False, True], ids=["unsharded", "sharded"])
def test_duplicate_indices_native_and_correct(tmp_path, sharded):
    arr, data = _make_1d(tmp_path, sharded=sharded)
    idx = np.array([7, 7, 100, 7, 4000, 4000, 1], dtype=np.int64)  # repeats

    with count_fallbacks() as fb:
        got = arr.get_coordinate_selection(idx)

    np.testing.assert_array_equal(got, data[idx])
    assert fb[0] == 0


def test_csr_style_row_gather_native(tmp_path):
    """The real use case: gather scattered CSR rows -> a flat gather over data/indices."""
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    n_obs, n_var = 2000, 500
    X = sp.random(n_obs, n_var, density=0.05, format="csr", dtype="float32", random_state=0)
    X.sort_indices()

    root = zarr.open_group(str(tmp_path / "csr.zarr"), mode="w")
    for name, buf in (("data", X.data), ("indices", X.indices.astype("int64")), ("indptr", X.indptr.astype("int64"))):
        a = root.create_array(name=name, shape=buf.shape, chunks=(max(1, buf.shape[0] // 20),), dtype=buf.dtype)
        a[:] = buf

    rows = np.sort(rng.choice(n_obs, size=128, replace=False))
    indptr = root["indptr"][...]
    gather = np.concatenate([np.arange(indptr[r], indptr[r + 1]) for r in rows]).astype(np.int64)

    with count_fallbacks() as fb:
        got_data = root["data"].get_coordinate_selection(gather)
        got_indices = root["indices"].get_coordinate_selection(gather)

    truth = X[rows]
    np.testing.assert_array_equal(got_data, truth.data)
    np.testing.assert_array_equal(got_indices, truth.indices)
    assert fb[0] == 0, "CSR row gather fell back to python-zarr"


def test_contiguous_run_still_slice_fast_path(tmp_path):
    """A contiguous integer run must stay a slice (no fallback, no coord path)."""
    arr, data = _make_1d(tmp_path, sharded=True)
    idx = np.arange(100, 228, dtype=np.int64)  # contiguous
    with count_fallbacks() as fb:
        got = arr.get_coordinate_selection(idx)
    np.testing.assert_array_equal(got, data[idx])
    assert fb[0] == 0


def _make_2d_dense(tmp_path, *, n: int = 4000, ncol: int = 256, chunk: int = 64, shard: int = 512):
    store = LocalStore(str(tmp_path / "d.zarr"))
    arr = zarr.create_array(
        store=store, shape=(n, ncol), chunks=(chunk, ncol), shards=(shard, ncol), dtype="float32"
    )
    data = np.arange(n * ncol, dtype="float32").reshape(n, ncol)
    arr[:] = data
    return arr, data


@pytest.mark.parametrize(
    "pattern",
    ["sorted", "unsorted", "duplicate"],
)
def test_dense_row_gather_native(tmp_path, pattern):
    """dense[rows] (2-D, scattered rows on axis 0, full columns) serves natively."""
    arr, data = _make_2d_dense(tmp_path)
    rng = np.random.default_rng(0)
    if pattern == "sorted":
        rows = np.sort(rng.choice(arr.shape[0], 200, replace=False))
    elif pattern == "unsorted":
        rows = rng.choice(arr.shape[0], 200, replace=False)
    else:
        rows = np.sort(rng.integers(0, arr.shape[0], 200))

    with count_fallbacks() as fb:
        got = arr[rows]

    np.testing.assert_array_equal(got, data[rows])
    assert fb[0] == 0, f"dense row gather ({pattern}) fell back instead of native"


def test_dense_int_drop_falls_back(tmp_path):
    """An integer index that DROPS an axis (dim mismatch) must fall back, not misdecode."""
    arr, data = _make_2d_dense(tmp_path, n=64, ncol=64, chunk=32, shard=64)
    with count_fallbacks(writes=True) as fb:
        got = arr.oindex[3, np.array([0, 40, 7])]  # int row (dropped) + discontiguous cols
    np.testing.assert_array_equal(got, data[3][[0, 40, 7]])
    assert fb[0] >= 1, "int-drop 2-D indexing should fall back to python-zarr"


def test_scattered_write_falls_back(tmp_path):
    """Native coord indexing is read-only; a scattered WRITE must use the fallback and be correct."""
    arr, data = _make_1d(tmp_path, sharded=True)
    idx = np.array([3, 17, 900, 4001], dtype=np.int64)
    vals = np.array([1.5, 2.5, 3.5, 4.5], dtype="float32")
    with count_fallbacks() as fb:
        arr.set_coordinate_selection(idx, vals)
    np.testing.assert_array_equal(arr.get_coordinate_selection(idx), vals)
    assert fb[0] >= 1, "scattered write should have fallen back to python-zarr"
