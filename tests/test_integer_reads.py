from __future__ import annotations

import numpy as np
import pytest
import zarr


@pytest.mark.parametrize("shards", [None, (12, 12)])
@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
@pytest.mark.parametrize("axis", [0, 1])
def test_integer_reads(tmp_path, shards, compressors, axis):
    data = np.arange(23 * 19, dtype=np.int32).reshape(23, 19)
    arr = zarr.create_array(
        tmp_path,
        shape=data.shape,
        dtype=data.dtype,
        chunks=(4, 4),
        shards=shards,
        compressors=compressors,
        fill_value=-1,
    )
    arr[:16, :16] = data[:16, :16]
    data[16:] = -1
    data[:, 16:] = -1
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        mixed = np.array([18, 2, 10, 2, 5, 0, 9, 4, 0, 12, 17])
        for indices in (
            mixed,
            np.sort(mixed),
            np.sort(mixed)[::-1],
            np.array([3, 3, 3]),
            np.array([0, -1, 5]),
            np.arange(data.shape[axis]) % 3 == 0,
        ):
            key = [slice(1, 18)] * 2
            key[axis] = indices
            expected = data[tuple(key)]
            np.testing.assert_array_equal(arr.oindex[tuple(key)], expected)


@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
def test_integer_axis_between_slices(tmp_path, compressors):
    data = np.arange(12 * 16 * 20, dtype=np.int32).reshape(12, 16, 20)
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(3, 4, 5),
        shards=data.shape,
        compressors=compressors,
    )
    # Both slices skip their first chunk. Only the indexed axis revisits a chunk.
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        key = (slice(4, 11), np.array([9, 8, 1, 9, 13]), slice(6, 19))
        np.testing.assert_array_equal(arr.oindex[key], data[key])


def test_integer_reads_1d(tmp_path):
    data = np.arange(31, dtype=np.int32)
    zarr.create_array(tmp_path, data=data, chunks=(4,), shards=(12,))
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        for indices in (
            [9, 0, 9, 2, 30, 12, 0],  # interleaved output across shards
            [10, 8, 7, 5, 2, 1],  # descending across three inner chunks
            [3, 0, 3, 1, 2],  # shuffled source, consecutive output
            [1, 9, 3, 6, 9, 1],  # revisit the same inner chunk
        ):
            key = np.array(indices, dtype=np.int32)
            np.testing.assert_array_equal(arr.oindex[key], data[key])


def test_invalid_integer_descriptors():
    from zarrs._internal import ChunkItem

    for indices, positions in [
        ([-1, 0], [0, 1]),
        ([0, 1], [0, -1]),
        ([0, 4], [0, 1]),
        ([1, 2], [0, 2]),
        ([2], [0, 1]),
    ]:
        with pytest.raises(IndexError):
            ChunkItem("a", [np.array(indices)], (4,), [np.array(positions)], (2,))


def test_invalid_axis_pairings():
    from zarrs._internal import ChunkItem

    full = slice(None)
    rows = np.array([3, 0])
    shape = (4, 4)
    with pytest.raises(IndexError, match="multiple integer axes"):
        ChunkItem("a", [rows, rows], shape, [full, full], (2, 2))
    with pytest.raises(IndexError, match="mismatched integer axes"):
        ChunkItem("a", [rows, full], shape, [full, rows], shape)
    with pytest.raises(IndexError, match="missing source integer axis"):
        ChunkItem("a", [full, full], shape, [rows, full], shape)
    with pytest.raises(IndexError, match="dimensions"):
        ChunkItem("a", [rows, full], shape, [full], shape)
    with pytest.raises(IndexError, match="dimensions"):
        ChunkItem("a", [np.array([0])], (4,), [], (1,))


def test_sharding_coalescing_config(tmp_path, monkeypatch):
    from zarrs._internal import CodecPipelineImpl

    if zarr.config.get("array.sharding_coalesce_max_bytes", None) is None:
        pytest.skip("This zarr version lacks sharding coalescing settings")

    data = np.arange(64, dtype=np.int32)
    zarr.create_array(tmp_path, data=data, chunks=(8,), shards=(32,), compressors=None)
    calls = []
    original = CodecPipelineImpl.retrieve_chunks_and_apply_index

    def track(self, chunks, output, coalescing):
        calls.append(coalescing)
        return original(self, chunks, output, coalescing)

    monkeypatch.setattr(CodecPipelineImpl, "retrieve_chunks_and_apply_index", track)
    with zarr.config.set(
        {
            "array.sharding_coalesce_max_gap_bytes": 100,
            "array.sharding_coalesce_max_bytes": 512,
        }
    ):
        first = zarr.open_array(tmp_path, mode="r")
        second = zarr.open_array(
            tmp_path, mode="r", config={"sharding_coalesce_max_gap_bytes": 0}
        )
    for array in (first, second, first):
        np.testing.assert_array_equal(array.oindex[[0, 2, 4]], data[[0, 2, 4]])
    np.testing.assert_array_equal(first[1:5], data[1:5])
    assert calls == [(100, 512), (0, 512), (100, 512), (100, 512)]


@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
def test_sharded_integer_reads_across_shards(tmp_path, compressors):
    # The first shard is fully covered, the second is only partially covered.
    # An omitted inner chunk still counts toward coverage and must read as fill.
    data = np.arange(128 * 16, dtype=np.int32).reshape(128, 16)
    data[8:16] = -1
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(8, 16),
        shards=(64, 16),
        compressors=compressors,
        fill_value=-1,
    )
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        for rows in (
            [64, 0, 8, 16, 24, 64, 32, 40, 48, 56, 0],
            [80, 8, 64, 9, 72, 10, 64],
            [8, 10, 9],
        ):
            key = np.asarray(rows)
            np.testing.assert_array_equal(arr.oindex[key, :1], data[key, :1])


@pytest.mark.parametrize("shards", [None, (16, 8)])
@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
@pytest.mark.parametrize("axis", [0, 1])
def test_complete_indexed_chunks(tmp_path, shards, compressors, axis):
    data = np.arange(32 * 8, dtype=np.int32).reshape(32, 8)
    data[8:12] = -1
    if axis:
        data = data.T.copy()
        if shards is not None:
            shards = shards[::-1]
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(8, 4) if axis else (4, 8),
        shards=shards,
        compressors=compressors,
        fill_value=-1,
    )
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        for rows in (
            [4, 5, 6, 7],
            [2, 4, 5, 6, 7, 9],
            [16, 17, 18, 19, 0, 1, 2, 3],
            [0, 16, 1, 17, 2, 18, 3, 19],
            [0, 1, 1, 3, 7, 6, 5, 4],
            [8, 9, 10, 11],
        ):
            for cols in (slice(None), slice(1, 6)):
                key = (cols, np.asarray(rows)) if axis else (np.asarray(rows), cols)
                np.testing.assert_array_equal(arr.oindex[key], data[key])


@pytest.mark.parametrize("shards", [None, (8, 8)])
@pytest.mark.parametrize("strict", [False, True])
def test_transposed_integer_read_dispatch(tmp_path, monkeypatch, shards, strict):
    from zarrs._internal import CodecPipelineImpl

    data = np.arange(16 * 8, dtype=np.int32).reshape(16, 8)
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(4, 4),
        shards=shards,
        filters=[zarr.codecs.TransposeCodec(order=(1, 0))],
        compressors=None,
    )
    calls = []
    original = CodecPipelineImpl.retrieve_chunks_and_apply_index

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(CodecPipelineImpl, "retrieve_chunks_and_apply_index", track)
    with zarr.config.set({"codec_pipeline.strict": strict}):
        arr = zarr.open_array(tmp_path, mode="r")
        np.testing.assert_array_equal(arr[1:5, :], data[1:5, :])
        assert calls
        calls.clear()
        indices = np.array([9, 0, 9, 2, 15])
        np.testing.assert_array_equal(arr.oindex[indices, :1], data[indices, :1])
        assert bool(calls) is strict


@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
def test_inner_chunk_groups(tmp_path, compressors):
    data = np.arange(64, dtype=np.int32)
    data[16:24] = -1
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(8,),
        shards=(32,),
        compressors=compressors,
        fill_value=-1,
    )
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        for indices in (
            [6, 2, 6, 0],
            [0, 7, 8, 8, 16, 23, 24, 31],
            [25, 28, 1, 0, 0, 19, 17],
            [31, 26, 23, 9, 7, 0],
            [2, 17, 7, 31, 17, 2],
            [3, 35, 38, 0, 7, 9, 54, 7],
        ):
            key = np.array(indices)
            np.testing.assert_array_equal(arr.oindex[key], data[key])


@pytest.mark.parametrize("axis_len", [129, 2**40])
def test_output_position_bounds(axis_len):
    from zarrs._internal import ChunkItem

    # Cross bitmap word boundaries and cover a sparse, very large output axis.
    # Repeated input indices are valid. Repeated output positions are not.
    positions = np.array([0, 63, 64, 127, axis_len - 1], dtype=np.int64)
    indices = np.zeros(len(positions), dtype=np.int64)

    def describe():
        return ChunkItem("a", [indices], (1,), [positions], (axis_len,))

    describe()
    positions[-1] = axis_len
    with pytest.raises(IndexError, match="outside selection"):
        describe()


def test_repeated_output_position_within_key(tmp_path):
    from zarrs._internal import ChunkItem

    data = np.arange(129, dtype=np.int64)
    a = zarr.create_array(tmp_path, data=data, chunks=(129,), compressors=None)
    impl = a._async_array.codec_pipeline.impl
    out = np.full_like(data, -1)
    positions = data.copy()
    positions[-1] = 64
    bad = ChunkItem("c/0", [data], data.shape, [positions], data.shape)
    with pytest.raises(RuntimeError, match="overlapping output"):
        impl.retrieve_chunks_and_apply_index([bad], out)
    np.testing.assert_array_equal(out, -1)


@pytest.mark.parametrize("endian", ["little", "big"])
def test_indexed_byte_windows(tmp_path, endian):
    data = np.arange(9 * 8 * 12, dtype=np.int32).reshape(9, 8, 12)
    data[4:8] = -1  # missing chunk
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(4, 8, 12),
        serializer=zarr.codecs.BytesCodec(endian=endian),
        compressors=None,
        fill_value=-1,
    )
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(tmp_path, mode="r")
        for key in (
            (np.array([1, 1, 2, 5, 8]), slice(3, 4), slice(7, 8)),
            (slice(2, 3), np.array([2, 4, 4, 7]), slice(5, 6)),
            (slice(2, 3), slice(4, 5), np.array([3, 5, 5, 8])),
            (np.array([3, 1, 3]), slice(2, 5), slice(3, 8)),
            (np.array([2, 2]), slice(3, 4), slice(4, 8)),
            (slice(1, 2), np.array([4, 2, 4]), slice(7, 9)),
            (slice(2, 3), slice(4, 5), np.array([7, 3, 7])),
            (slice(1, 4), slice(4, 5), np.array([7, 3, 7])),
            (np.array([8, 1, 7, 8, 5]), slice(4, 5), slice(2, 4)),
            (np.array([8, 3, 0, 7]), slice(None), slice(None)),
        ):
            np.testing.assert_array_equal(arr.oindex[key], data[key])


def test_scatter_across_keys_refuses_overlap_before_io(tmp_path):
    from zarrs._internal import ChunkItem

    a = zarr.create_array(tmp_path, data=np.arange(8), chunks=(4,), compressors=None)
    impl = a._async_array.codec_pipeline.impl
    out = np.full(4, -1, dtype=np.int64)

    def item(key, pos):
        return ChunkItem(key, [np.array([0, 2])], (4,), [np.array(pos)], (4,))

    with pytest.raises(RuntimeError, match="incomplete scattered"):
        impl.retrieve_chunks_and_apply_index([item("c/0", [0, 2])], out)
    np.testing.assert_array_equal(out, -1)
    with pytest.raises(RuntimeError, match="overlapping output"):
        impl.retrieve_chunks_and_apply_index(
            [item("c/0", [0, 2]), item("c/1", [2, 3])], out
        )
    np.testing.assert_array_equal(out, -1)


def test_slices_and_indexed_reads_use_the_pipeline(tmp_path):
    import sys

    data = np.arange(64, dtype=np.int32)
    zarr.create_array(tmp_path, data=data, chunks=(8,), compressors=None)
    # An impossible worker count only fails if the new pipeline is entered.
    with zarr.config.set(
        {"codec_pipeline.strict": True, "codec_pipeline.read_workers": sys.maxsize}
    ):
        a = zarr.open_array(tmp_path, mode="r")
        with pytest.raises(RuntimeError, match="invalid read pipeline limits"):
            a[1:19]
        with pytest.raises(RuntimeError, match="invalid read pipeline limits"):
            a[:]
        with pytest.raises(RuntimeError, match="invalid read pipeline limits"):
            a.oindex[[1, 2, 4, 17]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_indexed_output_conversion(tmp_path, dtype):
    from zarr.core.buffer.cpu import NDBuffer

    data = np.arange(64, dtype=np.int32)
    a = zarr.create_array(tmp_path, data=data, chunks=(8,))
    target = np.empty(4, dtype=dtype)
    rows = np.array([3, 10, 5, 5])
    a.get_orthogonal_selection(rows, out=NDBuffer(target))
    np.testing.assert_array_equal(target, data[rows].astype(dtype))


def test_unaligned_integer_vector(tmp_path):
    from zarrs._internal import ChunkItem

    data = np.arange(32, dtype=np.int32)
    a = zarr.create_array(tmp_path, data=data, chunks=(8,))
    key = np.frombuffer(bytearray(25), np.int64, offset=1)
    key[:] = [1, 4, 3]
    assert not key.flags.aligned
    np.testing.assert_array_equal(a.oindex[key], data[key])
    with pytest.raises(IndexError, match="unaligned"):
        ChunkItem("a", [key], (8,), [slice(None)], (3,))


def test_destination_shape_checked_before_writes(tmp_path):
    from zarrs._internal import ChunkItem

    data = np.arange(4, dtype=np.int64)
    a = zarr.create_array(tmp_path, data=data, chunks=(4,), compressors=None)
    full = [slice(None)]
    item = ChunkItem("c/0", [data], (4,), full, (4,))
    out = np.full((2, 2), -1, dtype=data.dtype)
    with pytest.raises(RuntimeError, match="invalid slice projection"):
        a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index([item], out)
    np.testing.assert_array_equal(out, -1)


@pytest.mark.parametrize("rows", [[0, 1], [0, 2], [0, 4]])
def test_integer_read_into_fortran_output(tmp_path, rows):
    from zarr.core.buffer.cpu import NDBuffer

    data = np.arange(64, dtype=np.int32).reshape(8, 8)
    a = zarr.create_array(tmp_path, data=data, chunks=(4, 4), compressors=None)
    out = np.empty((2, 8), dtype=data.dtype, order="F")
    a.get_orthogonal_selection((rows, slice(None)), out=NDBuffer(out))
    np.testing.assert_array_equal(out, data[rows])


def test_chunk_shape_overflow():
    from zarrs._internal import ChunkItem

    full = [slice(None)] * 2
    with pytest.raises(IndexError, match="chunk size overflow"):
        ChunkItem("a", [np.array([0]), slice(None)], (2**63, 2), full, (1, 2))


@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
async def test_overlapping_indexed_outputs_are_rejected(tmp_path):
    import asyncio

    from aiohttp import web
    from obstore.store import HTTPStore
    from zarr.storage import ObjectStore

    from zarrs._internal import ChunkItem

    data = np.arange(8, dtype=np.int32)
    await zarr.api.asynchronous.create_array(
        tmp_path, data=data, chunks=(8,), compressors=None
    )
    started, release = asyncio.Event(), asyncio.Event()

    @web.middleware
    async def hold_payload(request, handler):
        if request.path.startswith("/c/"):
            started.set()
            await release.wait()
        return await handler(request)

    app = web.Application(middlewares=[hold_payload])
    app.router.add_static("/", tmp_path)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        store = HTTPStore.from_url(
            f"http://127.0.0.1:{runner.addresses[0][1]}",
            client_options={"allow_http": True},
            retry_config={"max_retries": 0},
        )
        arr = await zarr.api.asynchronous.open_array(
            store=ObjectStore(store, read_only=True), mode="r"
        )
        read = arr.codec_pipeline.impl.retrieve_chunks_and_apply_index
        full = [slice(None)]
        indices = np.array([1, 4], dtype=np.int64)
        item = ChunkItem("c/0", [indices], (8,), full, (2,))
        output = np.full(3, -1, dtype=data.dtype)
        first = asyncio.create_task(asyncio.to_thread(read, [item], output[:2]))
        try:
            await asyncio.wait_for(started.wait(), 5)
            with pytest.raises(ValueError, match="borrow"):
                await asyncio.wait_for(asyncio.to_thread(read, [item], output[1:]), 5)
        finally:
            release.set()
            await first
        np.testing.assert_array_equal(output, [1, 4, -1])
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
def test_repeated_slices_in_one_key(tmp_path, sharded, compressors):
    from zarrs._internal import ChunkItem

    data = np.arange(32 * 8, dtype=np.int32).reshape(32, 8)
    data[8:16] = -1
    a = zarr.create_array(
        tmp_path,
        data=data,
        chunks=(8, 8) if sharded else data.shape,
        shards=data.shape if sharded else None,
        compressors=compressors,
        fill_value=-1,
    )
    # Multiple BasicIndexer projections can repeat input rows, including a
    # projection crossing a missing inner chunk. Output rows remain disjoint.
    parts = [slice(5, 10), slice(17, 18), slice(5, 7)]
    expected = np.concatenate([data[part, 2:6] for part in parts])
    out = np.empty_like(expected)
    items = []
    pos = 0
    for part in parts:
        end = pos + part.stop - part.start
        items.append(
            ChunkItem(
                "c/0/0",
                [part, slice(2, 6)],
                data.shape,
                [slice(pos, end), slice(None)],
                out.shape,
            )
        )
        pos = end
    a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index(items, out)
    np.testing.assert_array_equal(out, expected)


def test_overlapping_slices_rejected_before_writes(tmp_path):
    from zarrs._internal import ChunkItem

    a = zarr.create_array(tmp_path, data=np.arange(8), chunks=(4,), compressors=None)
    out = np.full(4, -1, dtype=np.int64)
    items = [
        ChunkItem(f"c/{i}", [slice(0, 2)], (4,), [slice(0, 2)], out.shape)
        for i in range(2)
    ]
    with pytest.raises(RuntimeError, match="overlapping output"):
        a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index(items, out)
    np.testing.assert_array_equal(out, -1)


def test_negative_coordinates_do_not_wrap():
    from zarrs._internal import ChunkItem

    with pytest.raises(IndexError, match="outside selection"):
        ChunkItem("a", [np.array([-2])], (2**64 - 1,), [slice(None)], (1,))


def test_output_view_must_alias_original(tmp_path):
    from zarrs._internal import ChunkItem

    class CopyOnView(np.ndarray):
        def view(self, *args, **kwargs):
            return super().view(*args, **kwargs).copy()

    data = np.arange(4, dtype=np.int64)
    a = zarr.create_array(tmp_path, data=data, chunks=(4,), compressors=None)
    out = np.full_like(data, -1).view(CopyOnView)
    item = ChunkItem("c/0", [slice(None)], (4,), [slice(None)], (4,))
    with pytest.raises(ValueError, match="share the contiguous output"):
        a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index([item], out)
    assert (out == -1).all()


@pytest.mark.parametrize("compressors", [None, [zarr.codecs.ZstdCodec()]])
@pytest.mark.parametrize("tiles", [False, True])
def test_source_runs_keep_mapping_positions(tmp_path, compressors, tiles):
    from zarrs._internal import ChunkItem

    data = np.arange(64 * 2048, dtype=np.int32).reshape(64, 2048)
    data[8:16, 1024:] = -1
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(8, 1024) if tiles else data.shape,
        shards=data.shape if tiles else None,
        compressors=compressors,
        fill_value=-1,
    )
    a = zarr.open_array(tmp_path, mode="r")
    read = a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index
    for rows in ([2, 3, 28, 29], [7, 8, 9, 60, 61], [2, 2, 61], [29, 28, 3, 2]):
        src = np.array(rows)
        dest = np.arange(len(src))
        for pos in (dest, dest[::-1], np.roll(dest, 1), np.argsort(dest % 2)):
            out = np.empty((len(src), data.shape[1]), dtype=data.dtype)
            item = ChunkItem(
                "c/0/0", [src, slice(None)], data.shape, [pos, slice(None)], out.shape
            )
            read([item], out, (0, 4096))
            np.testing.assert_array_equal(out[pos], data[src])

    # The second source run starts at position two, relative to a nonzero origin.
    out = np.empty((6, data.shape[1]), dtype=data.dtype)
    items = [
        ChunkItem(
            "c/0/0",
            [np.array(rows), slice(None)],
            data.shape,
            [target, slice(None)],
            out.shape,
        )
        for rows, target in [([2, 3], slice(0, 2)), ([7, 8, 60, 61], slice(2, 6))]
    ]
    read(items, out, (0, 4096))
    np.testing.assert_array_equal(out, data[[2, 3, 7, 8, 60, 61]])


@pytest.mark.parametrize("limit", [4, 5, 64])
@pytest.mark.parametrize("sharded", [False, True])
def test_gapped_runs_into_packed_rows(tmp_path, limit, sharded):
    from zarrs._internal import ChunkItem

    data = np.arange(2 * 256 * 1024, dtype=np.int32).reshape(2, 256, 1024)
    zarr.create_array(
        tmp_path,
        data=data,
        chunks=(1, 128, 1024) if sharded else data.shape,
        shards=data.shape if sharded else None,
        compressors=None,
    )
    # Two two-row runs fit together at exactly five rows. The far row
    # qualifies the selection for sparse reads with the default split gate.
    rows = np.array([3, 4, 6, 7, 9, 10, 126], dtype=np.int64)
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.open_array(tmp_path, mode="r")
        read = a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index
        for target in (
            slice(None),
            np.arange(6, -1, -1),
            np.array([2, 6, 0, 3, 4, 5, 1]),
        ):
            out = np.full((1, len(rows), 1024), -1, dtype=np.int32)
            item = ChunkItem(
                "c/0/0/0",
                [slice(1, 2), rows, slice(None)],
                data.shape,
                [slice(None), target, slice(None)],
                out.shape,
            )
            read([item], out, (4096, limit * 4096))
            expected = np.empty_like(out)
            expected[:, target, :] = data[1:2, rows, :]
            np.testing.assert_array_equal(out, expected)


def test_fragmented_reads_at_iovec_limit(tmp_path):
    data = np.arange(65536, dtype=np.int32)
    zarr.create_array(tmp_path, data=data, chunks=data.shape, compressors=None)
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.uncompressed_split_min_avg_gap_bytes": 0,
        }
    ):
        a = zarr.open_array(tmp_path, mode="r")
        for rows in (
            # Each selected value costs one slot and each internal gap another.
            np.arange(512) * 2,
            np.arange(513) * 2,
            # Reversed output costs one slot per value. The distant run
            # stays direct while the 1,025-value read uses a buffer.
            np.r_[0:1024, 40000:40032][::-1].copy(),
            np.r_[0:1025, 40000:40032][::-1].copy(),
        ):
            np.testing.assert_array_equal(a.oindex[rows], data[rows])


@pytest.mark.parametrize("ahead", [128, 192, 1024, 1 << 20])
def test_packed_rows_across_batch_boundaries(tmp_path, ahead):
    from zarrs._internal import ChunkItem

    data = np.arange(20001 * 16, dtype=np.int32).reshape(-1, 16)
    zarr.create_array(tmp_path, data=data, chunks=data.shape, compressors=None)
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.read_workers": 1,
            "codec_pipeline.decode_workers": 1,
            "codec_pipeline.read_ahead_bytes": ahead,
            "codec_pipeline.uncompressed_split_min_avg_gap_bytes": 0,
        }
    ):
        a = zarr.open_array(tmp_path, mode="r")
        read = a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index
        # The long selection exceeds the iovec limit when merged into one read.
        for rows, limit in (
            (np.array([0, 2, 4, 6, 10000]), 448),
            (np.array([0, 10000, 2]), 256),
            (np.r_[1:4099:2, 20000], 1 << 20),
        ):
            out = np.full((len(rows), 16), -1, dtype=np.int32)
            item = ChunkItem(
                "c/0/0", [rows, slice(None)], data.shape, [slice(None)] * 2, out.shape
            )
            read([item], out, (64, limit))
            np.testing.assert_array_equal(out, data[rows])


@pytest.mark.parametrize("ahead", [512 << 10, 2 << 20])
@pytest.mark.parametrize("missing", [False, True])
def test_gapped_planes_across_read_ahead(tmp_path, ahead, missing):
    shape = (256, 1024, 1)
    data = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    if missing:
        zarr.create_array(
            tmp_path,
            shape=shape,
            chunks=shape,
            dtype=data.dtype,
            compressors=None,
            fill_value=42,
        )
        data.fill(42)
    else:
        zarr.create_array(tmp_path, data=data, chunks=shape, compressors=None)
    # The first two runs merge into 804 KiB. Only the larger budget
    # permits direct output, so the smaller one exercises buffered copying.
    rows = np.r_[0:100, 101:201, 255]
    with zarr.config.set(
        {"codec_pipeline.strict": True, "codec_pipeline.read_ahead_bytes": ahead}
    ):
        a = zarr.open_array(tmp_path, mode="r")
        np.testing.assert_array_equal(a.oindex[rows, :, :], data[rows])


def test_sharded_batch_rejects_mismatched_rank(tmp_path):
    from zarrs._internal import ChunkItem

    zarr.create_array(
        tmp_path, shape=(8,), chunks=(2,), shards=(4,), dtype="i4", compressors=None
    )
    a = zarr.open_array(tmp_path, mode="r")
    out = np.empty((2, 2), dtype="i4")
    items = [
        ChunkItem(
            "c/0",
            [slice(0, 1), np.array([0, 3])],
            (2, 4),
            [slice(i, i + 1), slice(None)],
            out.shape,
        )
        for i in range(2)
    ]
    with pytest.raises(RuntimeError, match="dimensions differ"):
        a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index(
            items, out, (0, 4096)
        )


@pytest.mark.parametrize("ahead", [8192, 2**20])
def test_sharded_batch_with_dense_and_sparse_inner_rows(tmp_path, ahead):
    from zarrs._internal import ChunkItem

    data = np.arange(128 * 1024, dtype="i4").reshape(128, 1024)
    zarr.create_array(
        tmp_path, data=data, chunks=(4, 1024), shards=data.shape, compressors=None
    )
    with zarr.config.set(
        {
            "codec_pipeline.read_ahead_bytes": ahead,
            "codec_pipeline.uncompressed_split_min_avg_gap_bytes": 0,
        }
    ):
        a = zarr.open_array(tmp_path, mode="r")
        read = a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index
        first = np.array([1, 0, 1, 0, 70, 72])
        second = np.array([7, 9, 79, 81])
        out = np.empty((10, 1024), dtype="i4")
        items = [
            ChunkItem(
                "c/0/0", [rows, slice(None)], data.shape, [dest, slice(None)], out.shape
            )
            for rows, dest in [(first, slice(0, 6)), (second, slice(6, 10))]
        ]
        read(items, out, (4096, 2**20))
        np.testing.assert_array_equal(out, data[np.r_[first, second]])
