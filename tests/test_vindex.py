"""Vectorized (vindex) reads and writes whose points zarr reorders by chunk."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

from zarrs.utils import DiscontiguousArrayError

if TYPE_CHECKING:
    from pathlib import Path

ZARRS = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}


def _create(
    path: Path,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None = None,
) -> np.ndarray:
    values = np.arange(np.prod(shape), dtype="f8").reshape(shape)
    zarr.create_array(path, shape=shape, chunks=chunks, shards=shards, dtype="f8")[
        :
    ] = values
    return values


def _open(path: Path, *, strict: bool) -> zarr.Array:
    with zarr.config.set({**ZARRS, "codec_pipeline.strict": strict}):
        return zarr.open_array(path, mode="r+")


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("shape", "chunks", "shards", "index"),
    [
        pytest.param((40,), (10,), None, (np.array([15, 3, 4, 5]),), id="1d"),
        pytest.param(
            (40,), (10,), None, (np.array([25, 13, 14, 2, 3, 4]),), id="1d-3-chunks"
        ),
        pytest.param(
            (12, 14),
            (2, 5),
            None,
            (np.array([9, 1, 1]), np.array([3, 11, 12])),
            id="2d",
        ),
        pytest.param(
            (12, 14),
            (2, 5),
            (4, 10),
            (np.array([9, 1, 1]), np.array([3, 11, 12])),
            id="2d-sharded",
        ),
    ],
)
def test_points_reordered_by_chunk(
    tmp_path: Path,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None,
    index: tuple[np.ndarray, ...],
    *,
    strict: bool,
) -> None:
    """zarr reorders these points by chunk, and hands over the output positions of each chunk
    as an array. In each chunk they are consecutive, so zarrs serves reads, array writes and
    scalar writes, even in strict mode."""
    path = tmp_path / "a.zarr"
    values = _create(path, shape, chunks, shards)
    z = _open(path, strict=strict)
    np.testing.assert_array_equal(z.vindex[index], values[index])
    values[index] = -1.0 - np.arange(index[0].size)
    z.vindex[index] = values[index]
    np.testing.assert_array_equal(z[...], values)
    values[index] = 0.5
    z.vindex[index] = 0.5
    np.testing.assert_array_equal(z[...], values)


def test_scattered_output_positions_fall_back(tmp_path: Path) -> None:
    """In chunk 0, [15, 3, 16, 4] puts 3 and 4 at output positions 1 and 3, which is not a box
    of the output: zarrs refuses the read, and the fallback serves it."""
    path = tmp_path / "a.zarr"
    values = _create(path, (40,), (10,))
    index = (np.array([15, 3, 16, 4]),)
    with pytest.raises(DiscontiguousArrayError):
        _open(path, strict=True).vindex[index]
    np.testing.assert_array_equal(
        _open(path, strict=False).vindex[index], values[index]
    )
    # A scalar write does not use the output positions, so zarrs serves it
    z = _open(path, strict=True)
    z.vindex[index] = -1.0
    values[index] = -1.0
    np.testing.assert_array_equal(z[...], values)
    # ... in chunk order, in which chunk 0's [5, 4, 3] is one run
    z.vindex[np.array([15, 5, 4, 3])] = -2.0
    values[[15, 5, 4, 3]] = -2.0
    np.testing.assert_array_equal(z[...], values)


_argsort = np.argsort


def _argsort_ties_reversed(
    a: np.ndarray, *args: object, **kwargs: object
) -> np.ndarray:
    """A valid argsort that puts equal keys in reverse order, as an unstable sort may."""
    a = np.asarray(a)
    if a.ndim != 1 or args or kwargs:
        return _argsort(a, *args, **kwargs)
    return np.lexsort((-np.arange(a.size), a))


@pytest.mark.parametrize("value", ["array", "scalar"])
def test_points_of_a_chunk_in_any_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Before zarr 3.5, zarr sorts the points by chunk with an unstable sort, so a chunk's
    points can come in any order. Here they come reversed: chunk 0 gets [5, 4, 3]."""
    path = tmp_path / "a.zarr"
    values = _create(path, (40,), (10,))
    monkeypatch.setattr(np, "argsort", _argsort_ties_reversed)
    z = _open(path, strict=True)
    index = (np.array([15, 3, 4, 5]),)
    np.testing.assert_array_equal(z.vindex[index], values[index])
    values[index] = -1.0 - np.arange(4) if value == "array" else -1.0
    z.vindex[index] = values[index] if value == "array" else -1.0
    np.testing.assert_array_equal(z[...], values)


@pytest.mark.parametrize("strict", [False, True])
def test_mask_whose_points_zarr_reorders(tmp_path: Path, *, strict: bool) -> None:
    """A mask is read and written point by point too, chunk by chunk."""
    path = tmp_path / "a.zarr"
    values = _create(path, (12, 14), (4, 5))
    mask = np.zeros((12, 14), dtype=bool)
    mask[0, 0:3] = mask[1, 12:14] = mask[2, 7] = True
    z = _open(path, strict=strict)
    np.testing.assert_array_equal(z.vindex[mask], values[mask])
    values[mask] = -1.0 - np.arange(mask.sum())
    z.vindex[mask] = values[mask]
    np.testing.assert_array_equal(z[...], values)
