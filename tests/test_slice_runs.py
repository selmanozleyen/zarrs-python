from __future__ import annotations

import numpy as np
import pytest
import zarr

from zarrs._internal import ChunkItem


@pytest.mark.parametrize("sharded", [False, True])
def test_raw_slice_batch(tmp_path, sharded):
    data = np.arange(64 * 8, dtype=np.int32).reshape(64, 8)
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(
            str(tmp_path / "rows"),
            data=data,
            chunks=(16 if sharded else 64, 8),
            shards=(64, 8) if sharded else None,
            compressors=None,
        )
        for start, stop in ((2, 8), (14, 19), (0, 64)):
            np.testing.assert_array_equal(a[start:stop, :], data[start:stop])
            np.testing.assert_array_equal(a[start:stop, 1:4], data[start:stop, 1:4])

        # Consecutive, repeated, overlapping and separated source slices.
        for starts in ((8, 0), (0, 0), (4, 0), (31, 12)):
            output = np.empty((16, 8), dtype=data.dtype)
            items = [
                ChunkItem(
                    a.metadata.encode_chunk_key((0, 0)),
                    [slice(x, x + 8), slice(None)],
                    data.shape,
                    [slice(y, y + 8), slice(None)],
                    output.shape,
                )
                for x, y in zip(starts, (0, 8), strict=True)
            ]
            a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index(
                items, output
            )
            expected = np.concatenate([data[x : x + 8] for x in starts])
            np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("sharded", [False, True])
def test_fragmented_destination(tmp_path, sharded):
    data = np.arange(2 * 4096 * 4, dtype=np.int32).reshape(2, 4096, 4)
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(
            str(tmp_path / "blocks"),
            data=data,
            chunks=(2, 4096, 2),
            shards=data.shape if sharded else None,
            compressors=None,
        )
        for width in (1, 128, 1024, 1025, 4096):
            np.testing.assert_array_equal(a[:, :width, :], data[:, :width, :])
            np.testing.assert_array_equal(a[:, :width, 1:3], data[:, :width, 1:3])
