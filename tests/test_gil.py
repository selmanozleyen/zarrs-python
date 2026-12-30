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

from zarrs.pipeline import UnsupportedReadError

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


@pytest.fixture
def served_dir(tmp_path: Path) -> Generator[tuple[Path, str]]:
    """Serve a directory from a thread of this process, so that each response needs the GIL."""
    app = web.Application()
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
    yield tmp_path, f"http://127.0.0.1:{port}"
    asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result()
    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.close()


@pytest.mark.filterwarnings("ignore:Successfully reconstructed a store:RuntimeWarning")
def test_http_shard_read_falls_back_to_python(served_dir: tuple[Path, str]) -> None:
    path, url = served_dir
    data = np.arange(64).reshape(8, 8)
    zarr.create_array(path, data=data, shards=(8, 2), chunks=(1, 1))

    # With the GIL held, the server can't answer and the read times out.
    http_store = HTTPStore.from_url(
        url,
        client_options={"allow_http": True, "timeout": timedelta(seconds=5)},
        retry_config={"max_retries": 0},
    )
    store = ObjectStore(http_store, read_only=True)
    with zarr.config.set({"codec_pipeline.strict": True}):
        strict = zarr.open_array(store, mode="r")
    with pytest.raises(UnsupportedReadError):
        strict[:1]
    arr = zarr.open_array(store, mode="r")
    np.testing.assert_array_equal(arr[:1], data[:1])
