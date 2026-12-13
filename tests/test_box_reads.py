"""Exercise the pooled basic read path without falling back to zarr-python."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

if TYPE_CHECKING:
    from pathlib import Path

STRICT = {
    "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
    "codec_pipeline.strict": True,
}


@pytest.mark.parametrize(
    "compressed", [True, False], ids=["compressed", "uncompressed"]
)
@pytest.mark.parametrize("shards", [None, (16, 12, 10)], ids=["unsharded", "sharded"])
def test_whole_chunks_never_written_read_as_fill(
    tmp_path: Path, compressed, shards
) -> None:
    """A whole-array read decodes each chunk into its box; a chunk never written is fill."""
    shape, chunks = (32, 24, 20), (8, 6, 5)
    path = tmp_path / "partial.zarr"
    z = zarr.create_array(
        path,
        dtype="f8",
        shape=shape,
        chunks=chunks,
        shards=shards,
        fill_value=-1.5,
        compressors="auto" if compressed else None,
    )
    values = np.full(shape, -1.5)
    values[:16, 6:18, :] = np.arange(16 * 12 * 20, dtype="f8").reshape(16, 12, 20)
    z[:16, 6:18, :] = values[:16, 6:18, :]
    with zarr.config.set(STRICT):
        np.testing.assert_array_equal(zarr.open_array(path, mode="r")[:], values)
