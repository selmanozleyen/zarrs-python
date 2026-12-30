from __future__ import annotations

import numpy as np
import pytest
import zarr

from zarrs._internal import ChunkItem
from zarrs.pipeline import UnsupportedReadError


def test_dropped_axis_across_chunks(tmp_path):
    # Regression #208. Dropping the leading axis leaves two output slices.
    data = np.arange(100).reshape(10, 10)
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(
            tmp_path / "rows", data=data, chunks=(5, 5), compressors=None
        )
    np.testing.assert_array_equal(a[5], data[5])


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
        read = a._async_array.codec_pipeline.impl.try_read_slices
        assert read([], np.empty(0, dtype=np.uint8))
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
            assert read(items, output.reshape(-1).view(np.uint8))
            expected = np.concatenate([data[x : x + 8] for x in starts])
            np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("sharded", [False, True])
def test_fragmented_destination(tmp_path, sharded):
    data = np.arange(2 * 4096 * 4, dtype=np.int32).reshape(2, 4096, 4)
    # Separate files have interleaved output spans and require Python.
    with zarr.config.set({"codec_pipeline.strict": sharded}):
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


@pytest.mark.parametrize("sharded", [False, True])
def test_compressed_read_falls_back(tmp_path, sharded):
    data = np.arange(64, dtype=np.int32)
    path = tmp_path / "compressed"
    a = zarr.create_array(
        path,
        data=data,
        chunks=(16,),
        shards=(64,) if sharded else None,
        compressors=[zarr.codecs.ZstdCodec()],
    )
    np.testing.assert_array_equal(a[5:37], data[5:37])
    np.testing.assert_array_equal(a[:], data)
    with zarr.config.set({"codec_pipeline.strict": True}):
        strict = zarr.open_array(path, mode="r")
    with pytest.raises(UnsupportedReadError):
        strict[5:37]


def test_missing_chunk_declines_before_writing(tmp_path):
    a = zarr.create_array(
        tmp_path / "missing",
        shape=(8,),
        dtype="i4",
        chunks=(4,),
        compressors=None,
        fill_value=-1,
    )
    a[:4] = np.arange(4, dtype=np.int32)
    items = [
        ChunkItem(
            a.metadata.encode_chunk_key((i,)),
            [slice(None)],
            (4,),
            [slice(4 * i, 4 * i + 4)],
            (8,),
        )
        for i in range(2)
    ]
    out = np.full(8, 99, dtype=np.int32)
    assert not a._async_array.codec_pipeline.impl.try_read_slices(
        items, out.view(np.uint8)
    )
    np.testing.assert_array_equal(out, 99)
    np.testing.assert_array_equal(a[:], [0, 1, 2, 3, -1, -1, -1, -1])


def test_output_borrow_and_overlap(tmp_path):
    data = np.arange(8, dtype=np.uint8)
    a = zarr.create_array(tmp_path / "overlap", data=data, compressors=None)
    read = a._async_array.codec_pipeline.impl.try_read_slices
    key = a.metadata.encode_chunk_key((0,))
    items = [
        ChunkItem(key, [slice(i, i + 4)], (8,), [slice(1, 5)], (8,)) for i in (0, 4)
    ]
    out = np.full(8, 99, dtype=np.uint8)
    assert not read(items, out)
    np.testing.assert_array_equal(out, 99)
    out.flags.writeable = False
    with pytest.raises(ValueError, match="not writeable"):
        read(items[:1], out)
    np.testing.assert_array_equal(out, 99)
