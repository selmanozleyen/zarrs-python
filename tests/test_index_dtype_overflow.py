"""An index array's dtype must not change which selections are accepted.

Subtracting in the incoming dtype inverts the comparison, because on an unsigned array a
decrease wraps to a large positive step -- ``np.diff(np.array([255, 0], "uint8"))`` is
``[1]``, so the most extreme possible decrease reads as consecutive and the slice built
from it, ``slice(255, 1)``, is empty. uint64 is worse than wrong: zarr 3.1 to 3.3 hand it
over promoted to float64 (they subtract an int64 chunk offset), which loses exactness above
2**53.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

from zarrs.utils import (
    DiscontiguousArrayError,
    _as_int64_batch_info,
    make_slice_selection,
    runs_axis,
)

if TYPE_CHECKING:
    from pathlib import Path

# zarr 3.1 makes every axis of an orthogonal selection an index array (`np.ix_`), so its
# selections never reach the pipeline as one sorted integer axis, and are not served.
ZARR_3_1 = tuple(int(part) for part in zarr.__version__.split(".")[:2]) < (3, 2)
needs_zarr_3_2 = pytest.mark.skipif(
    ZARR_3_1, reason="zarr 3.1 hands over orthogonal selections as np.ix_ arrays"
)

# No fallback to hide behind: a selection zarrs cannot serve must raise rather than be
# served correctly by zarr-python and look like a passing test.
STRICT = {
    "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
    "codec_pipeline.index_array_reads": True,
    "codec_pipeline.strict": True,
}
# zarr 3.1 to 3.3 hand over uint8 as int64 and uint64 as float64; later versions hand over
# both as int64. uint16 and uint32 take uint8's path.
UNSIGNED = ["uint8", "uint64"]


@pytest.fixture
def sharded(tmp_path: Path) -> tuple[Path, np.ndarray]:
    path = tmp_path / "a.zarr"
    values = np.arange(32 * 40, dtype="float32").reshape(32, 40)
    zarr.create_array(
        path, shape=values.shape, dtype="float32", chunks=(4, 5), shards=(16, 20)
    )[:] = values
    return path, values


def test_wraparound_decrease_is_not_consecutive() -> None:
    """[255, 0] as uint8 differences to 1. It is a decrease of 255, not a step of 1.

    `make_slice_selection` differences directly, so go through the boundary that
    normalises: neither half is a guarantee alone.
    """
    selection = (np.array([255, 0], dtype="uint8"),)
    ((_, _, chunk_selection, _, _),) = _as_int64_batch_info([
        (None, None, selection, selection, True)
    ])
    with pytest.raises(DiscontiguousArrayError):
        make_slice_selection(chunk_selection)


def test_float_indices_are_cast_to_int64() -> None:
    """The float64 indices zarr 3.1 to 3.3 hand over for uint64 are positions all the same."""
    selection = (np.array([3.0, 4.0, 9.0]),)
    ((_, _, chunk_selection, _, _),) = _as_int64_batch_info([
        (None, None, selection, selection, True)
    ])
    (indices,) = chunk_selection
    assert indices.dtype == np.int64
    np.testing.assert_array_equal(indices, [3, 4, 9])


@pytest.mark.parametrize("dtype", UNSIGNED)
def test_consecutive_unsigned_still_collapses(dtype: str) -> None:
    """The fix must not reject what was always valid."""
    (result,) = make_slice_selection((np.array([7, 8, 9], dtype=dtype),))
    assert result == slice(7, 10, 1)


@needs_zarr_3_2
@pytest.mark.usefixtures("every_run_served")
@pytest.mark.parametrize("dtype", UNSIGNED)
def test_unsigned_rows_read_the_same_as_signed(dtype: str, sharded) -> None:
    """A selection's dtype is not part of its meaning."""
    path, values = sharded
    rows = [3, 4, 5, 11, 12, 27]
    with zarr.config.set(STRICT):
        array = zarr.open_array(path, mode="r")
        unsigned = array[np.array(rows, dtype=dtype), :]
        signed = array[np.array(rows, dtype="int64"), :]
    np.testing.assert_array_equal(unsigned, values[rows, :])
    np.testing.assert_array_equal(unsigned, signed)


@needs_zarr_3_2
@pytest.mark.parametrize("dtype", UNSIGNED)
def test_unsigned_descending_rows_are_read_or_refused(dtype: str, sharded) -> None:
    """Rows 27 and 3 land in different shards, so each arrives alone and looks orderable.

    zarr versions with zarr-developers/zarr-python#4285 make 3 chunk-relative against shard 1
    and hand over [-13], which must be refused rather than read as a slice. Later versions
    hand over [3], which is read.
    """
    path, values = sharded
    with zarr.config.set(STRICT):
        array = zarr.open_array(path, mode="r")
        try:
            got = array[np.array([27, 3], dtype=dtype), :]
        except DiscontiguousArrayError:
            return
    np.testing.assert_array_equal(got, values[[27, 3], :])


def test_negative_chunk_relative_index_is_refused() -> None:
    """A negative index must never become a slice bound: `slice(-13, -12)` is an empty
    subset near the end of the chunk, not the row the caller asked for."""
    with pytest.raises(DiscontiguousArrayError):
        runs_axis(
            (np.array([-13]), slice(0, 20, 1)), (slice(0, 1), slice(0, 20)), (20, 20)
        )


@needs_zarr_3_2
@pytest.mark.usefixtures("every_run_served")
def test_sorted_selections_never_produce_a_negative_bound(sharded) -> None:
    """The guard above must not be firing on ordinary reads."""
    path, values = sharded
    rng = np.random.default_rng(0)
    with zarr.config.set(STRICT):
        array = zarr.open_array(path, mode="r")
        for _ in range(50):
            rows = np.sort(rng.choice(32, size=rng.integers(1, 8), replace=False))
            np.testing.assert_array_equal(array[rows, :], values[rows, :])
