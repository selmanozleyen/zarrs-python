from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

import zarrs._internal

# With the `stats` feature, the index cache's counters show what was remembered.
reset_shard_index_cache_stats = getattr(
    zarrs._internal, "reset_shard_index_cache_stats", lambda: None
)
shard_index_cache_stats = getattr(zarrs._internal, "shard_index_cache_stats", None)

if TYPE_CHECKING:
    from pathlib import Path

N = 8_192
CHUNK = 1_024
SHARD = 4_096

ZARRS = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}


@pytest.fixture
def array(tmp_path: Path) -> tuple[Path, np.ndarray]:
    values = np.arange(N, dtype=np.float32)
    path = tmp_path / "a"
    with zarr.config.set(ZARRS):
        z = zarr.create_array(
            path,
            dtype=values.dtype,
            shape=values.shape,
            chunks=(CHUNK,),
            shards=(SHARD,),
        )
        z[:] = values
    return path, values


def test_the_gate_signal_still_means_what_it_did(
    array: tuple[Path, np.ndarray],
) -> None:
    """`store.read_only` decides whether anything is cached, so a zarr change would matter."""
    path, _ = array
    assert zarr.open_array(path, mode="r").store.read_only is True
    assert zarr.open_array(path, mode="r+").store.read_only is False
    assert zarr.open_array(path, mode="a").store.read_only is False


def test_repeated_integer_reads_agree(array: tuple[Path, np.ndarray]) -> None:
    """The second read of a shard uses the remembered index and must not differ."""
    path, truth = array
    selection = np.sort(np.random.default_rng(0).choice(N, size=300, replace=False))

    reset_shard_index_cache_stats()
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r")
        first = z[selection]
        builds = shard_index_cache_stats()[2] if shard_index_cache_stats else 0
        for _ in range(3):
            np.testing.assert_array_equal(z[selection], first)
    np.testing.assert_array_equal(first, truth[selection])
    if shard_index_cache_stats is None:
        return
    _, array_hits, builds_after = shard_index_cache_stats()
    assert array_hits > 0, "the remembered index was never used"
    assert builds_after == builds, "a remembered index was built again"


@pytest.mark.parametrize("mode", ["r+", "a"])
def test_a_partial_write_then_an_integer_read(
    array: tuple[Path, np.ndarray], mode: str
) -> None:
    """Where a write is possible nothing is remembered, so a rewritten chunk reads back new."""
    path, truth = array
    expected = truth.copy()
    touched = np.arange(CHUNK, CHUNK + 200)
    untouched = np.arange(N - 200, N)

    reset_shard_index_cache_stats()
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode=mode)
        np.testing.assert_array_equal(z[touched], expected[touched])

        z[CHUNK : 2 * CHUNK] = 7.0
        expected[CHUNK : 2 * CHUNK] = 7.0

        np.testing.assert_array_equal(z[touched], expected[touched])
        np.testing.assert_array_equal(z[untouched], expected[untouched])
        np.testing.assert_array_equal(z[:], expected)
    if shard_index_cache_stats is not None:
        assert shard_index_cache_stats()[1] == 0, "a writable array remembered an index"


def test_a_write_that_falls_back_to_zarr_python(array: tuple[Path, np.ndarray]) -> None:
    """A write zarrs cannot describe goes to zarr-python, so nothing here needs invalidating."""
    path, truth = array
    expected = truth.copy()
    selection = np.sort(np.random.default_rng(2).choice(N, size=200, replace=False))

    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r+")
        np.testing.assert_array_equal(z[selection], expected[selection])

        # A non-contiguous integer-array write falls back to zarr-python.
        rows = np.array([5, 900, 3_000])
        z[rows] = -1.0
        expected[rows] = -1.0

        np.testing.assert_array_equal(z[selection], expected[selection])
        np.testing.assert_array_equal(z[:], expected)
