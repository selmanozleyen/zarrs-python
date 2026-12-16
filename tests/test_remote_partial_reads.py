"""Sharded partial reads through the HTTP and obstore adapters, against a local server.

The other remote tests read whole small arrays. These reach the adapters' range methods: a
selection out of file order inside a shard, across shards, and through a shard that was never
written, so its key is missing. Where a read path asks for several ranges of one key in one
call, a reordered answer would put bytes in the wrong place, which the value checks catch.
"""

from __future__ import annotations

import re
import threading
import warnings
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.codecs import BytesCodec, ShardingCodec
from zarr.storage import FsspecStore, ObjectStore

import zarrs._internal

FILL = -1.0
SHAPE = (16, 16)


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with single `Range: bytes=a-b` requests, which `http.server` ignores."""

    def log_message(self, *args) -> None:
        pass

    def send_head(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return None
        data = path.read_bytes()
        status, body = 200, data
        if m := re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "")):
            lo, hi = m.groups()
            start = int(lo) if lo else len(data) - int(hi)
            stop = min(int(hi) + 1, len(data)) if lo and hi else len(data)
            if start >= len(data):
                # Past the end, as for a value truncated after its index was read.
                self.send_error(416)
                return None
            status, body = 206, data[start:stop]
            self.server.ranges.append((self.path, start, stop))
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{len(data)}")
        self.end_headers()
        return body

    def do_GET(self) -> None:
        if (body := self.send_head()) is not None:
            self.wfile.write(body)

    def do_HEAD(self) -> None:
        self.server.heads.append(self.path)
        self.send_head()


@pytest.fixture
def served(tmp_path: Path):
    """A 16x16 array of 8x8 shards of 4x4 inner chunks, with the last shard never written."""
    values = np.arange(np.prod(SHAPE), dtype="f8").reshape(SHAPE)
    z = zarr.create_array(
        tmp_path / "a.zarr",
        shape=SHAPE,
        chunks=(4, 4),
        shards=(8, 8),
        dtype="f8",
        fill_value=FILL,
    )
    z[:8, :] = values[:8, :]
    z[8:, :8] = values[8:, :8]
    expected = values.copy()
    expected[8:, 8:] = FILL

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(RangeHandler, directory=str(tmp_path))
    )
    server.ranges, server.heads = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/a.zarr", expected, server
    server.shutdown()


# Rows out of order within a shard and across shards; columns run into the missing shard.
ROWS = np.array([9, 1, 6, 14, 3])
COLS = slice(2, 13)
# A span of rows across both shard rows: a basic slice, which zarrs serves (an integer-array
# selection falls back to zarr-python until the next PR).
SPAN = slice(1, 15)


def _check(arr: zarr.Array, expected: np.ndarray, ranges: list) -> None:
    np.testing.assert_array_equal(arr.oindex[ROWS, COLS], expected[ROWS][:, COLS])
    np.testing.assert_array_equal(arr[:], expected)
    assert any(path.endswith(("/c/0/0", "/c/1/0")) for path, *_ in ranges), (
        "no ranged read of a shard reached the server"
    )
    _assert_settled()


def _assert_settled() -> None:
    """Between calls every request permit is free and every read buffer is back."""
    read_in_flight = getattr(zarrs._internal, "read_in_flight", None)
    if read_in_flight is None:
        return  # built without the `stats` feature: nothing to read back
    in_flight = read_in_flight()
    assert in_flight is not None, "the read did not take the async-store path"
    width, free = in_flight
    assert free == width, f"{width - free} of {width} request permits still held"


def _open(kind: str, url: str) -> zarr.Array:
    """Read-only, so the shard indexes read once are remembered by the array."""
    if kind == "http":
        arr = zarr.open_array(url, mode="r")
        assert isinstance(arr.store, FsspecStore)
        return arr
    from obstore.store import HTTPStore

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return zarr.open_array(
            store=ObjectStore(
                HTTPStore.from_url(url, client_options={"allow_http": True}),
                read_only=True,
            )
        )


@pytest.mark.parametrize("kind", ["http", "obstore"])
def test_partial_reads(served, kind: str) -> None:
    url, expected, server = served
    _check(_open(kind, url), expected, server.ranges)


@pytest.mark.parametrize("kind", ["http", "obstore"])
def test_an_index_read_error_reaches_the_caller(
    served, tmp_path: Path, kind: str
) -> None:
    """Shard indexes are read as requests too: a shard too short for its index fails the
    read, names the shard, and gives every permit back."""
    url, expected, _server = served
    (tmp_path / "a.zarr" / "c" / "0" / "0").write_bytes(b"short")
    arr = _open(kind, url)
    with pytest.raises(Exception, match=r"c/0/0"):
        arr[SPAN, COLS]
    _assert_settled()
    np.testing.assert_array_equal(arr[8:, :], expected[8:, :])
    _assert_settled()


@pytest.mark.parametrize("kind", ["http", "obstore"])
def test_nested_shards(tmp_path: Path, kind: str) -> None:
    """The outer index comes from a request read ahead; inner indexes still read through the
    store, by range, from the same shard."""
    values = np.arange(64 * 48, dtype="f4").reshape(64, 48)
    z = zarr.create_array(
        tmp_path / "n.zarr",
        shape=values.shape,
        chunks=(32, 48),
        dtype="f4",
        compressors=None,
        serializer=ShardingCodec(
            chunk_shape=(16, 48),
            codecs=[ShardingCodec(chunk_shape=(4, 48), codecs=[BytesCodec()])],
        ),
    )
    z[:] = values
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(RangeHandler, directory=str(tmp_path))
    )
    server.ranges, server.heads = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        arr = _open(kind, f"http://127.0.0.1:{server.server_port}/n.zarr")
        rows = np.array([1, 17, 18, 40, 63])
        np.testing.assert_array_equal(arr.oindex[rows, 3:40], values[rows, 3:40])
        np.testing.assert_array_equal(arr[:], values)
        _assert_settled()
    finally:
        server.shutdown()


@pytest.mark.parametrize("kind", ["http", "obstore"])
def test_a_one_byte_read_ahead_still_reads_everything(served, kind: str) -> None:
    """Every job takes the whole budget, so each start waits for a decode to free it while a
    read is in flight: the wait must wake on freed bytes and lose none."""
    url, expected, server = served
    with zarr.config.set({"codec_pipeline.read_ahead_bytes": 1}):
        _check(_open(kind, url), expected, server.ranges)


@pytest.mark.parametrize("kind", ["http", "obstore"])
def test_a_bounded_range_needs_no_head(served, kind: str) -> None:
    """A chunk's range comes from its shard index, so its GET needs no HEAD for the size first.

    Once the indexes are remembered every request of a read is a ranged GET. obstore reads a
    shard index, a suffix of the shard, in one GET too; opendal has no suffix range, so the
    HTTP store still asks the size before an index.
    """
    url, expected, server = served
    arr = _open(kind, url)
    server.heads.clear()
    np.testing.assert_array_equal(arr[SPAN, COLS], expected[SPAN, COLS])
    if kind == "obstore":
        assert server.heads == [], f"HEAD before a GET: {server.heads}"

    server.heads.clear()
    server.ranges.clear()
    np.testing.assert_array_equal(arr[SPAN, COLS], expected[SPAN, COLS])
    assert server.ranges, "no ranged GET reached the server"
    assert server.heads == [], f"HEAD before a ranged GET: {server.heads}"


@pytest.mark.parametrize("kind", ["http", "obstore"])
def test_a_range_error_partway_through_a_read(
    served, tmp_path: Path, kind: str
) -> None:
    """A shard cut short after its index was remembered: its later ranges fail mid-read.

    The failure must reach the caller, the requests still out must give back their permits
    and buffers, and the array must go on reading the shards that are intact.
    """
    # With the `stats` feature, check the shard index was remembered rather than read again.
    reset_cache = getattr(zarrs._internal, "reset_shard_index_cache_stats", None)
    cache_stats = getattr(zarrs._internal, "shard_index_cache_stats", None)
    url, expected, _server = served
    arr = _open(kind, url)
    np.testing.assert_array_equal(arr[SPAN, COLS], expected[SPAN, COLS])

    shard = tmp_path / "a.zarr" / "c" / "0" / "0"
    data = shard.read_bytes()
    shard.write_bytes(data[: len(data) // 2])

    if reset_cache is not None:
        reset_cache()
    with pytest.raises(Exception, match=r"c/0/0"):
        arr[SPAN, COLS]
    assert cache_stats is None or cache_stats()[1] > 0, (
        "the index was read again, so no data range was asked past the cut"
    )
    _assert_settled()

    # Rows 8.. live in shards c/1/*, which are whole; the cut shard still fails, not hangs.
    np.testing.assert_array_equal(arr[8:, :], expected[8:, :])
    _assert_settled()
    with pytest.raises(Exception, match=r"c/0/0"):
        arr[:]
    _assert_settled()
