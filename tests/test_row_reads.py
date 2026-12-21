"""Values of integer-row reads that the general tests do not reach."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
from zarr.codecs import BytesCodec

if TYPE_CHECKING:
    from pathlib import Path

ZARRS_STRICT = {
    "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
    "codec_pipeline.strict": True,
}
SHAPE = (256, 64)
CHUNKS = (8, 64)
SHARDS = (32, 64)


@pytest.mark.parametrize("shards", [SHARDS, None], ids=["sharded", "unsharded"])
def test_scattered_rows_of_a_big_endian_array(tmp_path: Path, shards) -> None:
    """Stored bytes of a foreign byte order are swapped, not copied."""
    values = np.arange(SHAPE[0] * SHAPE[1], dtype=">f4").reshape(SHAPE)
    path = tmp_path / "big.zarr"
    zarr.create_array(
        path,
        dtype=values.dtype,
        shape=values.shape,
        chunks=CHUNKS,
        shards=shards,
        serializer=BytesCodec(endian="big"),
        compressors=None,
    )[:] = values
    rows = np.arange(0, SHAPE[0], 8)
    with zarr.config.set(ZARRS_STRICT):
        got = zarr.open_array(path, mode="r")[rows, :]
    np.testing.assert_array_equal(got, values[rows, :])


@pytest.mark.parametrize("shards", [SHARDS, None], ids=["sharded", "unsharded"])
def test_rows_of_chunks_never_written_read_as_fill(tmp_path: Path, shards) -> None:
    """Absent inner chunks, absent shards and absent chunks give the fill value."""
    path = tmp_path / "absent.zarr"
    arr = zarr.create_array(
        path,
        dtype="f4",
        shape=SHAPE,
        chunks=CHUNKS,
        shards=shards,
        compressors=None,
        fill_value=-1,
    )
    arr[:8] = 1  # one chunk; the rest of its shard and every other shard stay unwritten
    rows = np.array([1, 9, 20, 40, 255])
    with zarr.config.set(ZARRS_STRICT):
        got = zarr.open_array(path, mode="r")[rows]
    want = np.where(rows < 8, 1, -1)[:, None] * np.ones(SHAPE[1], "f4")
    np.testing.assert_array_equal(got, want)
