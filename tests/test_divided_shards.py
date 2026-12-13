from __future__ import annotations

import numpy as np
import pytest
import zarr

from .conftest import open_strict

# (shape, inner chunks, shards)
LAYOUTS = {
    # A shard 12 wide holding two 6-wide inner chunks, and two shards across the array.
    "divided-2d": ((64, 24), (8, 6), (16, 12)),
    # The shard grid halves the array's width, but each shard is one inner chunk wide.
    "banded-output-only": ((64, 24), (8, 12), (16, 12)),
    # The array ends mid inner chunk, so the last band is narrower than its inner chunk
    # yet keeps the inner chunk's row stride.
    "short-final-band": ((64, 20), (8, 6), (16, 12)),
    # The same division on axis 1, with a third axis below it taken whole.
    "divided-3d": ((32, 12, 4), (8, 6, 4), (16, 12, 4)),
}


@pytest.fixture(params=LAYOUTS.values(), ids=LAYOUTS.keys())
def divided(tmp_path, request):
    shape, chunks, shards = request.param
    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    zarr.create_array(
        store=tmp_path / "a.zarr",
        shape=shape,
        chunks=chunks,
        shards=shards,
        dtype=values.dtype,
    )[...] = values
    return open_strict(tmp_path / "a.zarr"), values


@pytest.mark.parametrize(
    "rows",
    [
        np.array([0, 3, 4, 5, 17, 30]),
        np.arange(0, 32),
        np.array([0, 31]),
        np.array([11]),
        np.array([7, 8]),  # across an inner chunk boundary
        np.array([15, 16]),  # across a shard boundary
        np.array([
            0,
            1,
        ]),  # low rows, where a wrong stride stays inside the decoded buffer
    ],
    ids=[
        "scattered",
        "every-row",
        "endpoints",
        "single",
        "chunk-edge",
        "shard-edge",
        "short-and-low",
    ],
)
def test_rows_match(divided, rows):
    array, values = divided
    np.testing.assert_array_equal(array[rows], values[rows])


@pytest.mark.parametrize(("lo", "hi"), [(0, 32), (3, 29), (7, 9), (15, 17)])
def test_slice_matches(divided, lo, hi):
    array, values = divided
    np.testing.assert_array_equal(array[lo:hi], values[lo:hi])
