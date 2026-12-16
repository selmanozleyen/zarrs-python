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
from zarr.storage import ObjectStore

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
            stop = int(hi) + 1 if lo and hi else len(data)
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
    server.ranges = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/a.zarr", expected, server.ranges
    server.shutdown()


# Rows out of order within a shard and across shards; columns run into the missing shard.
ROWS = np.array([9, 1, 6, 14, 3])
COLS = slice(2, 13)


def _check(arr: zarr.Array, expected: np.ndarray, ranges: list) -> None:
    np.testing.assert_array_equal(arr.oindex[ROWS, COLS], expected[ROWS][:, COLS])
    np.testing.assert_array_equal(arr[:], expected)
    assert any(path.endswith(("/c/0/0", "/c/1/0")) for path, *_ in ranges), (
        "no ranged read of a shard reached the server"
    )


def test_http_partial_reads(served) -> None:
    url, expected, ranges = served
    _check(zarr.open_array(url, mode="r"), expected, ranges)


def test_obstore_http_partial_reads(served) -> None:
    from obstore.store import HTTPStore

    url, expected, ranges = served
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        arr = zarr.open_array(
            store=ObjectStore(
                HTTPStore.from_url(url, client_options={"allow_http": True}),
                read_only=True,
            )
        )
        _check(arr, expected, ranges)
