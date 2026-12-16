from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

from zarrs.utils import (
    DiscontiguousArrayError,
    _as_int64_batch_info,
    make_slice_selection,
)

if TYPE_CHECKING:
    from pathlib import Path

# No fallback, so an unserved selection raises.
STRICT = {
    "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
    "codec_pipeline.strict": True,
}
# uint8 arrives as int64; uint64 alone arrives as float64. uint16/uint32 are uint8's path.
UNSIGNED = ["uint8", "uint64"]


@pytest.fixture
def sharded(tmp_path: Path) -> tuple[Path, np.ndarray]:
    path = tmp_path / "a.zarr"
    values = np.arange(32 * 40, dtype="float32").reshape(32, 40)
    zarr.create_array(
        path, shape=values.shape, dtype="float32", chunks=(4, 5), shards=(16, 20)
    )[:] = values
    return path, values


def _normalised(index: np.ndarray) -> tuple:
    selection = (index,)
    ((_, _, chunk_selection, _, _),) = _as_int64_batch_info([
        (None, None, selection, selection, True)
    ])
    return chunk_selection


def test_wraparound_decrease_is_not_consecutive() -> None:
    """[255, 0] on uint8 differences to +1, which reads as consecutive. Normalised, it is -255."""
    with pytest.raises(DiscontiguousArrayError):
        make_slice_selection(_normalised(np.array([255, 0], dtype="uint8")))


@pytest.mark.parametrize("dtype", UNSIGNED)
def test_consecutive_unsigned_still_collapses(dtype: str) -> None:
    """The normalisation must not reject what was always valid."""
    (result,) = make_slice_selection(_normalised(np.array([7, 8, 9], dtype=dtype)))
    assert result == slice(7, 10, 1)


@pytest.mark.parametrize("dtype", UNSIGNED)
def test_unsigned_rows_read_the_same_as_signed(dtype: str, sharded) -> None:
    """A selection's dtype is not part of its meaning."""
    path, values = sharded
    # Spanning shards, so this is scattered rather than one run.
    rows = [3, 4, 5, 11, 12, 27]
    with zarr.config.set(STRICT):
        array = zarr.open_array(path, mode="r")
        unsigned = array[np.array(rows, dtype=dtype), :]
        signed = array[np.array(rows, dtype="int64"), :]
    np.testing.assert_array_equal(unsigned, values[rows, :])
    np.testing.assert_array_equal(unsigned, signed)


def test_a_boolean_mask_reads_the_rows_it_marks(sharded) -> None:
    """A mask's positions are the selection."""
    path, values = sharded
    mask = np.zeros(len(values), dtype=bool)
    mask[4:8] = True
    with zarr.config.set(STRICT):
        masked = zarr.open_array(path, mode="r")[mask, :]
    np.testing.assert_array_equal(masked, values[4:8, :])


def test_an_unreadable_index_dtype_is_declined() -> None:
    """A dtype that is no kind of position at all, rather than guessed at."""
    batch = [(None, None, np.array([3, 4], dtype="complex128"), slice(0, 2), False)]
    with pytest.raises(DiscontiguousArrayError):
        list(_as_int64_batch_info(batch))


def test_a_uint64_selection_arrives_as_float_and_is_served() -> None:
    """The reason float is accepted at all."""
    arriving = np.array([7, 8, 9], dtype="uint64") - np.intp(4)
    assert arriving.dtype == np.float64, (
        "if numpy stops promoting uint64 to float64 here, this test measures nothing"
    )
    selection = (arriving,)
    ((_, _, chunk_selection, _, _),) = _as_int64_batch_info([
        (None, None, selection, selection, True)
    ])
    assert chunk_selection[0].dtype == np.int64
    (result,) = make_slice_selection(chunk_selection)
    assert result.indices(100) == (3, 6, 1)


@pytest.mark.parametrize(
    "values",
    [
        [3.7, 4.7],  # both fractional
        [3.0, 4.5, 5.0],  # one fractional among whole
        [np.nan, 1.0],
        [np.inf, 1.0],
        [2.0**63, 1.0],  # outside int64, and it casts without complaint
    ],
)
def test_a_float_index_that_is_not_a_whole_position_is_refused(values) -> None:
    """`astype(np.int64)` would turn 3.7 into 3 in silence, where zarr-python raises."""
    selection = (np.array(values, dtype="float64"),)
    with pytest.raises(DiscontiguousArrayError):
        next(iter(_as_int64_batch_info([(None, None, selection, selection, True)])))


def test_an_all_false_mask_declines_rather_than_raising_IndexError() -> None:
    """`dim_selection[0]` on an empty index array raises `IndexError`, which never declines."""
    selection = (np.zeros(8, dtype=bool),)
    ((_, _, chunk_selection, _, _),) = _as_int64_batch_info([
        (None, None, selection, selection, True)
    ])
    assert chunk_selection[0].size == 0
    with pytest.raises(DiscontiguousArrayError):
        make_slice_selection(chunk_selection)


def test_a_uint64_position_past_int64_is_refused() -> None:
    """`astype(np.int64)` turns 2**63 into -2**63 in silence."""
    selection = (np.array([2**63, 2**64 - 1], dtype="uint64"),)
    with pytest.raises(DiscontiguousArrayError):
        next(iter(_as_int64_batch_info([(None, None, selection, selection, True)])))


def test_the_largest_int64_position_as_uint64_is_kept() -> None:
    (index,) = _normalised(np.array([2**63 - 1], dtype="uint64"))
    assert index.dtype == np.int64
    assert index[0] == 2**63 - 1


@pytest.mark.parametrize("dtype", UNSIGNED)
def test_unsigned_descending_rows_are_served(dtype: str, sharded) -> None:
    """Rows 27 and 3 land in different shards; read in storage order, then put back."""
    path, values = sharded
    rows = np.array([27, 3], dtype=dtype)
    with zarr.config.set(STRICT):
        got = zarr.open_array(path, mode="r")[rows, :]
    np.testing.assert_array_equal(got, values[rows.astype(np.intp), :])
