from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass

import numpy as np
import pytest
import zarr


@dataclass
class ChildResult:
    code: int
    error: str


def run_in_child(work, deadline: float = 30.0) -> ChildResult:
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        code = 0
        try:
            work()
        except BaseException as exc:  # noqa: BLE001
            os.write(write_fd, f"{type(exc).__name__}: {exc}".encode()[:4000])
            code = 3
        finally:
            os.close(write_fd)
        os._exit(code)

    os.close(write_fd)
    end = time.monotonic() + deadline
    status = None
    while time.monotonic() < end:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        time.sleep(0.02)
    else:
        # A child that finished inside the last sleep is not a hang, so look once more.
        done, status = os.waitpid(pid, os.WNOHANG)
        if not done:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            os.close(read_fd)
            pytest.fail(f"the child did not finish in {deadline}s, it deadlocked")

    message = os.read(read_fd, 4096).decode(errors="replace")
    os.close(read_fd)
    return ChildResult(os.waitstatus_to_exitcode(status), message)


def seeded(path: str) -> None:
    array = zarr.create_array(
        store=path,
        shape=(256, 256),
        chunks=(32, 32),
        dtype="int16",
        zarr_format=3,
    )
    array[:] = np.arange(256 * 256, dtype="int16").reshape(256, 256)


@pytest.fixture
def http_url(tmp_path):
    seeded(str(tmp_path / "a.zarr"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "http.server",
            str(port),
            "--bind",
            "127.0.0.1",
            "-d",
            str(tmp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), 0.1).close()
                break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.skip("the local http server did not come up")
        yield f"http://127.0.0.1:{port}/a.zarr"
    finally:
        server.kill()
        server.wait()


pytestmark = [
    pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX only"),
    # Python 3.12+ warns on fork() from a threaded process; forking one is the point here.
    pytest.mark.filterwarnings(
        "ignore:This process .* is multi-threaded:DeprecationWarning"
    ),
]


def assert_refused(result: ChildResult) -> None:
    assert result.code == 3, (
        f"expected a refusal, got exit {result.code}: {result.error}"
    )
    assert "RuntimeError" in result.error, result.error
    assert "forkserver" in result.error, result.error


def test_a_forked_child_is_refused_a_read(tmp_path) -> None:
    path = str(tmp_path / "a.zarr")
    seeded(path)
    zarr.open_array(path, mode="r")[:]

    assert_refused(run_in_child(lambda: zarr.open_array(path, mode="r")[:]))


def test_a_forked_child_is_refused_a_write(tmp_path) -> None:
    path = str(tmp_path / "a.zarr")
    seeded(path)

    def write() -> None:
        zarr.open_array(path, mode="r+")[:64, :64] = np.full((64, 64), 7, dtype="int16")

    assert_refused(run_in_child(write))
    np.testing.assert_array_equal(
        np.asarray(zarr.open_array(path, mode="r")[:2, :2]),
        np.array([[0, 1], [256, 257]], dtype="int16"),
    )


def test_a_forked_child_is_refused_an_inherited_remote_store(http_url) -> None:
    array = zarr.open_array(http_url, mode="r")
    array[:8, :8]

    assert_refused(run_in_child(lambda: array[:]))


def test_a_child_that_forked_before_any_use_is_allowed(tmp_path) -> None:
    path = str(tmp_path / "a.zarr")
    seeded(path)
    total = int(np.arange(256 * 256, dtype="int16").sum())

    # A fresh interpreter, because this one has already used zarrs and so is armed for good.
    script = textwrap.dedent(f"""
        import os, sys
        pid = os.fork()
        if pid == 0:
            import numpy as np, zarr
            zarr.config.set({{"codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
                             "codec_pipeline.strict": True}})
            got = int(np.asarray(zarr.open_array({path!r}, mode="r")[:]).sum())
            os._exit(0 if got == {total} else 4)
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
    """)
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, timeout=120
    )
    assert done.returncode == 0, done.stderr.decode()
