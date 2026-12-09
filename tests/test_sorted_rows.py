"""Sorted axis-0 integer selections are served by zarrs, and read the right rows."""

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore


def _no_fallback(arr):
    """Make zarr-python's own read raise, so a fallback fails the test."""
    pipeline = arr._async_array.codec_pipeline

    async def refuse(*args, **kwargs):
        raise AssertionError("fell back to zarr-python")

    object.__setattr__(pipeline.python_impl, "read", refuse)


@pytest.mark.parametrize(
    ("shape", "chunks", "shards", "compressors"),
    [
        ((96, 7, 5), (16, 7, 5), None, None),  # unsharded, uncompressed
        ((96, 7, 5), (16, 7, 5), None, "auto"),  # unsharded, zstd
        ((96, 7, 5), (8, 7, 5), (32, 7, 5), "auto"),  # sharded
        ((5000,), (64,), (1024,), "auto"),  # 1-D sharded, as a CSR data array
    ],
)
def test_sorted_rows(tmp_path, shape, chunks, shards, compressors):
    rng = np.random.default_rng()
    expected = rng.integers(0, 1000, size=shape, dtype="int32")
    kw = {"compressors": compressors} if compressors else {"compressors": None}
    arr = zarr.create_array(
        LocalStore(tmp_path), shape=shape, chunks=chunks, shards=shards, dtype="int32", **kw
    )
    arr[...] = expected
    arr = zarr.open_array(LocalStore(tmp_path, read_only=True))
    _no_fallback(arr)
    for k in (2, 7, shape[0] // 3, shape[0] - 1):
        rows = np.sort(rng.choice(shape[0], k, replace=False))
        np.testing.assert_array_equal(arr.oindex[rows], expected[rows])
    # runs of consecutive rows mixed with gaps, and a selection inside one chunk
    rows = np.array([1, 2, 3, 9, 10, 40, 41, 42, 43, shape[0] - 1])
    np.testing.assert_array_equal(arr.oindex[rows], expected[rows])
    np.testing.assert_array_equal(arr.oindex[np.array([0, 2])], expected[[0, 2]])
