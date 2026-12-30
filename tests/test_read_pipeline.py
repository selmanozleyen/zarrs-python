from __future__ import annotations

import numpy as np
import pytest
import zarr
from zarr.core.buffer.cpu import NDBuffer


def test_read_batch_iterator(tmp_path, monkeypatch):
    data = np.arange(16, dtype=np.int32)
    a = zarr.create_array(tmp_path, data=data, chunks=(4,))
    pipeline = type(a._async_array.codec_pipeline)
    read = pipeline.read

    async def read_once(self, batch_info, *args, **kwargs):
        await read(self, iter(batch_info), *args, **kwargs)

    monkeypatch.setattr(pipeline, "read", read_once)
    np.testing.assert_array_equal(a[1:12], data[1:12])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_read_output_conversion(tmp_path, dtype):
    data = np.arange(16, dtype=np.int32)
    a = zarr.create_array(tmp_path, data=data, chunks=(4,))
    target = np.empty(10, dtype=dtype)
    a.get_orthogonal_selection(slice(1, 11), out=NDBuffer(target))
    np.testing.assert_array_equal(target, data[1:11].astype(dtype))


@pytest.mark.parametrize("dtype", [np.uint8, np.int32])
@pytest.mark.parametrize("rows", [np.array([7, 2, 7, 9]), slice(2, 6)])
def test_masked_output(tmp_path, dtype, rows):
    data = np.arange(48, dtype=dtype).reshape(12, 4)
    a = zarr.create_array(tmp_path, data=data, chunks=(4, 4))
    target = np.ma.masked_all((4, 4), dtype=dtype)
    result = a.get_orthogonal_selection((rows, slice(None)), out=NDBuffer(target))
    for values in (target, result):
        assert not np.ma.getmaskarray(values).any()
        np.testing.assert_array_equal(np.ma.getdata(values), data[rows])


def test_strict_masked_output(tmp_path):
    from zarrs.pipeline import UnsupportedBufferError

    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(tmp_path, data=np.arange(4), chunks=(4,))
        target = np.ma.masked_all(2, dtype=a.dtype)
        with pytest.raises(UnsupportedBufferError):
            a.get_orthogonal_selection([1, 3], out=NDBuffer(target))
        assert np.ma.getmaskarray(target).all()


@pytest.mark.parametrize("selection", [slice(1, 4), np.array([1, 3])])
@pytest.mark.parametrize("fail", [False, True])
async def test_cancelled_read_waits_for_output(monkeypatch, tmp_path, selection, fail):
    import asyncio
    import threading

    from zarrs._internal import CodecPipelineImpl

    data = np.arange(8, dtype=np.int32)
    a = await zarr.api.asynchronous.create_array(tmp_path, data=data, chunks=(8,))
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()
    original = CodecPipelineImpl.retrieve_chunks_and_apply_index

    def blocked(*args):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10)
        original(*args)
        finished.set()
        if fail:
            raise OSError("read failed")

    monkeypatch.setattr(CodecPipelineImpl, "retrieve_chunks_and_apply_index", blocked)
    read = asyncio.create_task(a.get_orthogonal_selection(selection))
    try:
        await asyncio.wait_for(started.wait(), 5)
        for _ in range(2):
            read.cancel()
            await asyncio.sleep(0)
            assert not read.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await read
    assert finished.is_set()


async def test_cancelled_queued_read_never_writes(monkeypatch, tmp_path):
    import asyncio

    a = await zarr.api.asynchronous.create_array(
        tmp_path, data=np.arange(8, dtype=np.int32), chunks=(8,)
    )
    out = np.full(8, -1, dtype=np.int32)
    loop = asyncio.get_running_loop()
    queued = asyncio.Event()
    work = []

    def queue(executor, fn, *args):
        work.append((fn, args))
        queued.set()
        return loop.create_future()

    monkeypatch.setattr(loop, "run_in_executor", queue)
    read = asyncio.create_task(
        a.get_orthogonal_selection(slice(None), out=NDBuffer(out))
    )
    await asyncio.wait_for(queued.wait(), 5)
    read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(read, 5)
    # The executor may already have taken the job when the task was cancelled.
    ((fn, args),) = work
    fn(*args)
    np.testing.assert_array_equal(out, -1)


def test_read_exception_reaches_caller(monkeypatch, tmp_path):
    from zarrs._internal import CodecPipelineImpl

    a = zarr.create_array(tmp_path, data=np.arange(8), chunks=(8,))

    def fail(*args):
        raise OSError("read failed")

    monkeypatch.setattr(CodecPipelineImpl, "retrieve_chunks_and_apply_index", fail)
    with pytest.raises(OSError, match="read failed"):
        a[:]


@pytest.mark.parametrize("separate_reader", [False, True])
def test_shard_does_not_reuse_stale_offsets(tmp_path, separate_reader):
    a = zarr.create_array(
        tmp_path, shape=(16,), chunks=(4,), shards=(16,), dtype="i4", compressors=None
    )
    a[:4] = 1
    reader = zarr.open_array(tmp_path, mode="r") if separate_reader else a
    np.testing.assert_array_equal(reader[4:6], [0, 0])
    a[4:8] = 7
    np.testing.assert_array_equal(reader[4:6], [7, 7])


@pytest.mark.parametrize("key", [(1, slice(3, 6)), (slice(3, 6), 1)])
def test_dropped_axis_at_chunk_boundary(tmp_path, key):
    data = np.arange(64, dtype=np.int32).reshape(8, 8)
    a = zarr.create_array(tmp_path, data=data, chunks=(4, 4), compressors=None)
    np.testing.assert_array_equal(a[key], data[key])


@pytest.mark.parametrize(
    "setting", ["read_workers", "decode_workers", "read_ahead_bytes"]
)
def test_zero_read_limit_raises_on_open(tmp_path, setting):
    zarr.create_array(tmp_path, shape=(8,), chunks=(4,), dtype="i4")
    with (
        zarr.config.set({f"codec_pipeline.{setting}": 0}),
        pytest.raises(ValueError, match=setting),
    ):
        zarr.open_array(tmp_path, mode="r")


def test_read_settings_on_open(tmp_path):
    import mmap
    from unittest.mock import patch

    from zarrs._internal import CodecPipelineImpl

    zarr.create_array(tmp_path, shape=(8,), chunks=(4,), dtype="i4", compressors=None)
    split = "uncompressed_split_min_avg_gap_bytes"
    merge = "local_uncompressed_partial_max_gap_bytes"
    cap = "local_max_coalesced_bytes"
    with patch("zarrs.pipeline.CodecPipelineImpl", wraps=CodecPipelineImpl) as init:
        zarr.open_array(tmp_path, mode="r")
        assert init.call_args.kwargs["read_workers"] is None
        assert init.call_args.kwargs["decode_workers"] is None
        assert init.call_args.kwargs["read_ahead_bytes"] == 512 << 20
        assert init.call_args.kwargs["kept_decode_buffer_bytes"] == 512 << 20
        with zarr.config.set({"codec_pipeline.kept_decode_buffer_bytes": 0}):
            zarr.open_array(tmp_path, mode="r")
        assert init.call_args.kwargs["kept_decode_buffer_bytes"] == 0
        assert init.call_args.kwargs[split] == 65536
        assert init.call_args.kwargs[merge] == mmap.PAGESIZE
        assert init.call_args.kwargs[cap] == 1 << 20
        for limit in (0, 12345, None):
            with zarr.config.set({f"codec_pipeline.{cap}": limit}):
                zarr.open_array(tmp_path, mode="r")
            assert init.call_args.kwargs[cap] == limit
        for threshold in (0, 12345):
            with zarr.config.set({f"codec_pipeline.{split}": threshold}):
                zarr.open_array(tmp_path, mode="r")
            assert init.call_args.kwargs[split] == threshold
            assert init.call_args.kwargs[merge] == mmap.PAGESIZE
        for gap in (0, 12345, None):
            with zarr.config.set({f"codec_pipeline.{merge}": gap}):
                zarr.open_array(tmp_path, mode="r")
            assert init.call_args.kwargs[merge] == gap
            assert init.call_args.kwargs[split] == 65536


@pytest.mark.parametrize("key", [(1, slice(None)), (slice(None), 1), (1, slice(3, 5))])
def test_broadcast_scalar_with_dropped_axis(tmp_path, key):
    expected = np.arange(64, dtype=np.int32).reshape(8, 8)
    a = zarr.create_array(tmp_path, data=expected, chunks=(4, 4))
    a[key] = 42
    expected[key] = 42
    np.testing.assert_array_equal(a[:], expected)
    assert a[1, 1] == expected[1, 1]


@pytest.mark.parametrize(
    "key",
    [
        ([1, 1, 1], [0, 1, 4]),
        ([1, 1, 1], [1, 1, 1], [4, 0, 1]),
    ],
)
def test_vindex_inconsistent_chunk_outputs(tmp_path, key):
    shape = (5,) * len(key)
    expected = np.arange(5 ** len(key), dtype=np.int32).reshape(shape)
    a = zarr.create_array(tmp_path, data=expected, chunks=(3,) * len(key))
    np.testing.assert_array_equal(a.vindex[key], expected[key])


@pytest.mark.parametrize("compressors", [None, "auto"])
def test_missing_shard_then_populated(tmp_path, compressors):
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(
            tmp_path,
            shape=(16, 16),
            chunks=(1, 1),
            shards=(16, 16),
            dtype="i4",
            fill_value=17,
            compressors=compressors,
        )
        expected = np.full(a.shape, 17, dtype="i4")
        np.testing.assert_array_equal(a[:], expected)
        np.testing.assert_array_equal(a[1:12, 3:7], expected[1:12, 3:7])
        a[1:4, 3:5] = 9
        expected[1:4, 3:5] = 9
        np.testing.assert_array_equal(a[:], expected)
        np.testing.assert_array_equal(a[1:12, 3:7], expected[1:12, 3:7])


@pytest.mark.parametrize("sharded", [False, True])
def test_wide_raw_column_with_nonzero_offset(tmp_path, sharded):
    data = np.arange(32 * 32768, dtype=np.int32).reshape(32, 32768)
    with zarr.config.set(
        {"codec_pipeline.strict": True, "codec_pipeline.read_workers": 2}
    ):
        a = zarr.create_array(
            tmp_path,
            data=data,
            chunks=(8, 32768) if sharded else data.shape,
            shards=data.shape if sharded else None,
            compressors=None,
        )
        np.testing.assert_array_equal(a[3:28, 17:18], data[3:28, 17:18])
        np.testing.assert_array_equal(a[:, :1], data[:, :1])


@pytest.mark.parametrize("chunks", [(3, 5, 11), (3, 2, 6), (1, 5, 4), (2, 3, 11)])
@pytest.mark.parametrize("sharded", [False, True])
def test_wide_slices_3d(tmp_path, chunks, sharded):
    data = np.arange(6 * 10 * 22, dtype=np.int32).reshape(6, 10, 22)
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=chunks,
        shards=tuple(2 * n for n in chunks) if sharded else None,
        compressors=None,
    )
    with zarr.config.set(
        {
            "codec_pipeline.local_uncompressed_partial_max_gap_bytes": 0,
            "codec_pipeline.read_ahead_bytes": 8,
            "codec_pipeline.strict": True,
        }
    ):
        a = zarr.open_array(tmp_path, mode="r")
        for key in (
            np.s_[:, :, 4:5],
            np.s_[1:6, 2:8, 2:17],
            np.s_[:, 1:3, :],
            np.s_[2:5, 1:6, 1:22],
        ):
            np.testing.assert_array_equal(a[key], data[key])


@pytest.mark.parametrize("sharded", [False, True])
def test_big_endian_slices(tmp_path, sharded):
    data = np.arange(32 * 32, dtype=np.uint32).reshape(32, 32) * 65537
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(8, 8),
        shards=(16, 16) if sharded else None,
        serializer=zarr.codecs.BytesCodec(endian="big"),
        compressors=None,
    )
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.open_array(tmp_path, mode="r")
        for key in (np.s_[13, 26], np.s_[3:12, 14:29], np.s_[15:26, 10:11]):
            np.testing.assert_array_equal(a[key], data[key])


@pytest.mark.parametrize(("readers", "decoders"), [(1, 1), (1, 4), (4, 1)])
@pytest.mark.parametrize("compressors", [None, "auto"])
@pytest.mark.parametrize("shards", [None, (32, 16)])
def test_uneven_worker_counts(tmp_path, readers, decoders, compressors, shards):
    data = np.arange(64 * 16, dtype=np.int32).reshape(64, 16)
    settings = {"read_workers": readers, "decode_workers": decoders, "strict": True}
    with zarr.config.set({f"codec_pipeline.{k}": v for k, v in settings.items()}):
        a = zarr.create_array(
            tmp_path, data=data, chunks=(8, 8), shards=shards, compressors=compressors
        )
        rows = np.array([40, 3, 3, 63, 12, 13])
        for key in (slice(None), slice(3, 4), slice(5, 50), rows, rows[:1]):
            np.testing.assert_array_equal(a.oindex[key], data[key])
            np.testing.assert_array_equal(a.oindex[key, 2:7], data[key, 2:7])


@pytest.mark.parametrize("rows", [2, 3, 7])
@pytest.mark.parametrize("shards", [None, True])
def test_wide_slices_read_row_by_row(tmp_path, rows, shards):
    width = 1 << 18
    data = np.random.default_rng().integers(0, 255, (rows, width), dtype="u1")
    settings = {"read_workers": 2, "decode_workers": 2, "strict": True}
    with zarr.config.set({f"codec_pipeline.{k}": v for k, v in settings.items()}):
        a = zarr.create_array(
            tmp_path,
            data=data,
            chunks=data.shape,
            shards=data.shape if shards else None,
            compressors=None,
        )
        backward = np.arange(rows)[::-1]
        for r in (slice(None), slice(1, None), backward):
            for columns in (slice(5, -70_000), slice(0, width // 2)):
                np.testing.assert_array_equal(a.oindex[r, columns], data[r, columns])


@pytest.mark.parametrize(
    ("dtype", "fill"), [("f4", np.nan), ("f8", 1.5), ("i2", 258), ("u1", 7)]
)
def test_missing_chunks_repeat_the_fill_value(tmp_path, dtype, fill):
    data = np.full((12, 9), fill, dtype=dtype)
    data[:4] = 3
    a = zarr.create_array(
        tmp_path, shape=data.shape, chunks=(4, 9), dtype=dtype, fill_value=fill
    )
    a[:4] = data[:4]
    for key in (slice(None), slice(2, 11), np.array([9, 1, 9, 5])):
        for columns in (slice(None), slice(2, 7), slice(8, 9)):
            np.testing.assert_array_equal(a.oindex[key, columns], data[key][:, columns])
