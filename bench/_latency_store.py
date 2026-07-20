"""A local HTTP object-store that injects per-request latency.

Reproduces the cluster's I/O-latency-bound regime LOCALLY. zarrs reads via its own
Rust store (a Python store wrapper can't intercept it), but zarrs DOES support HTTP
stores (store.rs: HTTPFileSystem -> HttpStoreConfig). So we serve the on-disk zarr
over a threaded HTTP server that sleeps `latency_ms` per GET (each shard/chunk byte-range
fetch pays it), and point the pipeline at http://localhost:port. Now reads are
latency-bound and concurrent data/indices (and concurrent shard) fetches overlap --
exactly where annbatch's asyncio.gather and the native C2 concurrency matter.

MUST be threaded (ThreadingHTTPServer) or concurrent requests serialize and the whole
point is lost. MUST honour Range requests (sharded reads are partial GETs).
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


@contextlib.contextmanager
def inject_read_latency(latency_ms: float):
    """Add `latency_ms` to every array read (AsyncArray._get_selection), at the async layer.

    This is the ROBUST latency model (the HTTP object-store hits zarrs' Rust HTTP client
    friction for sharded arrays). It captures the decisive lever: a method that reads data
    and indices SEQUENTIALLY (anndata csr[rows], native C) pays 2x the latency; one that
    reads them CONCURRENTLY via asyncio.gather (annbatch B, native-concurrent C2) overlaps
    to 1x. It models per-array-read latency (data-vs-indices overlap), not within-array
    per-shard latency -- but data-vs-indices overlap is exactly the cluster differentiator.
    """
    from zarr.core.array import AsyncArray

    delay = latency_ms / 1000.0
    orig = AsyncArray._get_selection

    async def slow_get_selection(self, *args, **kwargs):
        await asyncio.sleep(delay)
        return await orig(self, *args, **kwargs)

    AsyncArray._get_selection = slow_get_selection
    try:
        yield
    finally:
        AsyncArray._get_selection = orig


class _LatencyRangeHandler(SimpleHTTPRequestHandler):
    latency_s: float = 0.0

    def log_message(self, *args):  # silence
        pass

    def do_GET(self):  # noqa: N802
        if self.latency_s:
            time.sleep(self.latency_s)
        rng = self.headers.get("Range")
        if not rng:
            return super().do_GET()
        # Serve a byte range (bytes=start-end | bytes=start-).
        path = self.translate_path(self.path)
        try:
            size = Path(path).stat().st_size
        except OSError:
            self.send_error(404)
            return
        try:
            units, _, spec = rng.partition("=")
            start_s, _, end_s = spec.partition("-")
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
        except ValueError:
            self.send_error(400)
            return
        end = min(end, size - 1)
        length = end - start + 1
        with open(path, "rb") as f:
            f.seek(start)
            body = f.read(length)
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):  # noqa: N802
        if self.latency_s:
            time.sleep(self.latency_s)
        return super().do_HEAD()


class LatencyServer:
    def __init__(self, root: str, latency_ms: float):
        self.root = str(root)
        handler = type(
            "H", (_LatencyRangeHandler,), {"latency_s": latency_ms / 1000.0}
        )
        self._handler_factory = partial(handler, directory=self.root)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_factory)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> LatencyServer:
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    def url(self, subpath: str = "") -> str:
        return f"http://127.0.0.1:{self.port}/{subpath}".rstrip("/")
