"""Reads must not hold the GIL while they wait for the store."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from threading import Thread
from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
from aiohttp import web
from obstore.store import HTTPStore
from zarr.storage import ObjectStore

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from typing import Literal


@pytest.fixture
def served_dir(tmp_path: Path) -> Generator[tuple[Path, str, list[int]]]:
    """Serve a directory from a thread of this process, so that each response needs the GIL."""
    lengths = []

    async def record(request: web.Request, response: web.StreamResponse) -> None:
        if request.method == "GET" and request.path.startswith("/c/"):
            assert response.content_length is not None
            lengths.append(response.content_length)

    app = web.Application()
    app.on_response_prepare.append(record)
    app.router.add_static("/", tmp_path)
    runner = web.AppRunner(app)

    async def start() -> int:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        return runner.addresses[0][1]

    loop = asyncio.new_event_loop()
    thread = Thread(target=loop.run_forever, daemon=True)
    thread.start()
    port = asyncio.run_coroutine_threadsafe(start(), loop).result()
    yield tmp_path, f"http://127.0.0.1:{port}", lengths
    asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result()
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
def test_partial_shard_read_releases_gil(
    served_dir: tuple[Path, str, list[int]],
) -> None:
    path, url, _ = served_dir
    data = np.arange(64).reshape(8, 8)
    zarr.create_array(path, data=data, shards=(8, 2), chunks=(1, 1))

    # With the GIL held, the server can't answer and the read times out.
    http_store = HTTPStore.from_url(
        url,
        client_options={"allow_http": True, "timeout": timedelta(seconds=5)},
        retry_config={"max_retries": 0},
    )
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(ObjectStore(http_store, read_only=True), mode="r")
    np.testing.assert_array_equal(arr[:1], data[:1])


@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
def test_remote_raw_ranges_ignore_local_gap(
    served_dir: tuple[Path, str, list[int]],
) -> None:
    path, url, lengths = served_dir
    data = np.arange(16, dtype="u1").reshape(2, 8)
    zarr.create_array(path, data=data, shards=(4, 8), chunks=(1, 8), compressors=None)
    store = HTTPStore.from_url(url, client_options={"allow_http": True})
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.local_uncompressed_partial_max_gap_bytes": 0,
        }
    ):
        a = zarr.open_array(ObjectStore(store, read_only=True), mode="r")
        np.testing.assert_array_equal(a[:, :1], data[:, :1])
    # Four index entries plus checksum, then two bytes separated by a seven-byte gap.
    assert lengths == [4 * 16 + 4, 9]


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
def test_remote_wide_column(
    served_dir: tuple[Path, str, list[int]], *, sharded: bool
) -> None:
    path, url, lengths = served_dir
    width = (1 << 20) + 2
    data = np.arange(4 * width, dtype="u1").reshape(4, width)
    zarr.create_array(
        path,
        data=data,
        chunks=(2 if sharded else 4, width),
        shards=data.shape if sharded else None,
        compressors=None,
    )
    store = HTTPStore.from_url(url, client_options={"allow_http": True})
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.local_uncompressed_partial_max_gap_bytes": None,
        }
    ):
        a = zarr.open_array(ObjectStore(store, read_only=True), mode="r")
        np.testing.assert_array_equal(a[:, 1:2], data[:, 1:2])
    index = [2 * 16 + 4] if sharded else []
    assert lengths == index + [1] * 4


@pytest.mark.parametrize("index_location", ["start", "end"])
@pytest.mark.parametrize("cache_size", [0, 8])
@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
def test_remote_shard_requests(
    served_dir: tuple[Path, str, list[int]],
    index_location: Literal["start", "end"],
    cache_size: int,
) -> None:
    path, url, lengths = served_dir
    data = np.arange(64, dtype="u1")
    zarr.create_array(
        path,
        data=data,
        chunks=(16,),
        shards={"shape": data.shape, "index_location": index_location},
        compressors=None,
    )
    store = HTTPStore.from_url(url, client_options={"allow_http": True})
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.shard_index_cache_size": cache_size,
        }
    ):
        a = zarr.open_array(ObjectStore(store, read_only=True), mode="r")
        # Four index entries plus checksum. A whole remote shard needs one GET.
        index_bytes = 4 * 16 + 4
        np.testing.assert_array_equal(a[:], data)
        assert lengths == [index_bytes + data.nbytes]
        for attempt in range(2):
            lengths.clear()
            np.testing.assert_array_equal(a[:8], data[:8])
            index = [] if cache_size and attempt else [index_bytes]
            assert lengths == [*index, 8]


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize(
    ("indices", "gap", "limit", "expected"),
    [
        ([2, 3, 18, 19], 16384, 1 << 20, [8192, 8192]),
        ([19, 18, 18, 3, 2], 16384, 1 << 20, [8192, 8192]),
        ([19, 2, 18, 3, 2], 57344, 1 << 20, [73728]),
        ([19, 2, 18, 3, 2], 57344, 16384, [8192, 8192]),
        # File order matters. Rows 31 and 32 merge before row 34.
        ([31, 32, 34], 4096, 12288, [4096, 8192]),
    ],
)
@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
def test_indexed_raw_windows(
    served_dir: tuple[Path, str, list[int]],
    indices: list[int],
    gap: int,
    limit: int,
    expected: list[int],
    *,
    sharded: bool,
) -> None:
    from zarrs._internal import ChunkItem

    path, url, lengths = served_dir
    data = np.arange(64 * 1024, dtype="i4").reshape(64, 1024)
    zarr.create_array(
        path,
        data=data,
        chunks=(32, 1024) if sharded else data.shape,
        shards=data.shape if sharded else None,
        compressors=None,
    )
    store = HTTPStore.from_url(url, client_options={"allow_http": True})
    with zarr.config.set(
        {
            "codec_pipeline.strict": True,
            "codec_pipeline.local_uncompressed_partial_max_gap_bytes": 0,
            "codec_pipeline.shard_index_cache_size": 0,
        }
    ):
        a = zarr.open_array(ObjectStore(store, read_only=True), mode="r")
        read = a._async_array.codec_pipeline.impl.retrieve_chunks_and_apply_index
        rows = np.array(indices)
        dest = np.roll(np.arange(len(rows)), 1)
        out = np.empty((len(rows), 1024), dtype=data.dtype)
        item = ChunkItem(
            "c/0/0", [rows, slice(None)], data.shape, [dest, slice(None)], out.shape
        )
        read([item], out, (gap, limit))
        np.testing.assert_array_equal(out[dest], data[rows])
        assert sorted(lengths) == ([36] if sharded else []) + expected
