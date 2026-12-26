"""Sorted integer-array reads reach the zarrs pipeline instead of falling back.

`strict` makes these categorical rather than merely correct: with no fallback, a selection
zarrs cannot serve raises instead of quietly returning the right answer via zarr-python's
pipeline. It must be set before the array is opened -- that is when the pipeline decides
whether it has a fallback -- so every test opens its own handle via `open_strict`.
"""

from __future__ import annotations

import json
import mmap
from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
from zarr.codecs import TransposeCodec
from zarr.storage import LocalStore

from zarrs._internal import ChunkItem, CodecPipelineImpl
from zarrs.utils import DiscontiguousArrayError, UnsupportedVIndexingError

if TYPE_CHECKING:
    from pathlib import Path

# zarr 3.1 makes every axis of an orthogonal selection an index array (`np.ix_`), so its
# selections never reach the pipeline as one sorted integer axis, and are not served.
ZARR_3_1 = tuple(int(part) for part in zarr.__version__.split(".")[:2]) < (3, 2)
needs_zarr_3_2 = pytest.mark.skipif(
    ZARR_3_1, reason="zarr 3.1 hands over orthogonal selections as np.ix_ arrays"
)

SHAPE = (32, 24)
CHUNKS = (8, 6)
PAGE = mmap.PAGESIZE
SHARDS = (16, 12)
ZARRS = {
    "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
    "codec_pipeline.index_array_reads": True,
}


def _write(path, values, chunks, shards) -> Path:
    zarr.create_array(
        path, dtype=values.dtype, shape=values.shape, chunks=chunks, shards=shards
    )[:] = values
    return path


@pytest.fixture
def sharded(tmp_path: Path) -> tuple[Path, np.ndarray]:
    values = np.arange(np.prod(SHAPE), dtype=np.float64).reshape(SHAPE)
    return _write(tmp_path / "2d.zarr", values, CHUNKS, SHARDS), values


@pytest.fixture
def sharded_1d(tmp_path: Path) -> tuple[Path, np.ndarray]:
    values = np.arange(64, dtype=np.float64)
    return _write(tmp_path / "1d.zarr", values, (8,), (16,)), values


def open_strict(path: Path) -> zarr.Array:
    """Open with no fallback, so an unsupported selection raises instead of being rerouted."""
    with zarr.config.set({**ZARRS, "codec_pipeline.strict": True}):
        return zarr.open_array(path, mode="r+")


# Each case spans chunk *and* shard boundaries, and mixes runs of length 1 with longer ones.
@needs_zarr_3_2
@pytest.mark.usefixtures("every_run_served")
@pytest.mark.parametrize(
    "index",
    [
        pytest.param(np.array([0, 3, 4, 5, 17, 30]), id="rows"),
        pytest.param((np.array([2, 3, 20]), slice(4, 18)), id="rows-slice"),
        # Do not drop: with zarrs 0.23 this raised `RuntimeError: incompatible offset`, which
        # the fallback does not catch.
        pytest.param((slice(6, 9), np.array([5, 6, 13])), id="slice-cols"),
        pytest.param((np.array([4, 5, 6, 29]), 7), id="rows-int"),
        pytest.param(np.array([0, 31]), id="rows-endpoints"),
        pytest.param(np.array([11]), id="single-row"),
        pytest.param(np.arange(0, 32), id="every-row"),
        # A repeat ends its run early and reads that index again into the next output slot.
        pytest.param(np.array([3, 3, 3]), id="all-repeats"),
        pytest.param(np.array([0, 0, 1, 2, 2]), id="repeats-either-side-of-a-run"),
    ],
)
def test_sorted_integer_array_read(
    sharded: tuple[Path, np.ndarray], index: object
) -> None:
    path, expected = sharded
    np.testing.assert_array_equal(open_strict(path)[index], expected[index])


# With the option, the runs of a chunk fall back when reading them as boxes does not pay.
@needs_zarr_3_2
@pytest.mark.parametrize(
    "index",
    [
        # Runs along an axis after one that reads several elements are read one by one.
        pytest.param((slice(None), np.array([0, 1, 7, 23])), id="cols"),
        pytest.param((slice(3, 30), np.arange(0, 24, 2)), id="every-other-col"),
        # Runs that average less than a page of the shard each.
        pytest.param(np.arange(1, 32, 2), id="every-other-row"),
    ],
)
def test_runs_that_do_not_pay_fall_back(
    sharded: tuple[Path, np.ndarray], index: object
) -> None:
    path, expected = sharded
    with pytest.raises(DiscontiguousArrayError):
        open_strict(path)[index]
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r")
        np.testing.assert_array_equal(z[index], expected[index])


@pytest.mark.usefixtures("every_run_served")
def test_sorted_vindex_1d(sharded_1d: tuple[Path, np.ndarray]) -> None:
    path, expected = sharded_1d
    index = np.array([0, 1, 5, 12, 13, 14, 63])
    z = open_strict(path)
    np.testing.assert_array_equal(z.vindex[index], expected[index])
    np.testing.assert_array_equal(z[index], expected[index])


def test_runs_are_read_while_they_average_a_page(tmp_path: Path) -> None:
    """Each run costs a box of work, so a chunk's runs are read only while they average a
    page of the chunk or more each. A repeated index starts a new run."""
    values = np.arange(4 * PAGE, dtype=np.uint8)
    path = _write(tmp_path / "pages.zarr", values, values.shape, None)
    z = open_strict(path)
    one_per_page = np.arange(0, 4 * PAGE, PAGE)
    np.testing.assert_array_equal(z[one_per_page], values[one_per_page])
    for five_runs in (np.arange(0, 10, 2), np.zeros(5, dtype=np.int64)):
        with pytest.raises(DiscontiguousArrayError):
            z[five_runs]


@needs_zarr_3_2
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"filters": [TransposeCodec(order=(1, 0))]}, id="transpose"),
        pytest.param(
            {"filters": [TransposeCodec(order=(1, 0))], "shards": (8, 2 * PAGE)},
            id="transpose-in-shard",
        ),
    ],
)
def test_runs_of_transposed_chunks_fall_back(tmp_path: Path, kwargs: dict) -> None:
    """zarrs partially decodes a list of boxes through a transpose codec element by
    element, so the runs of transposed chunks are left to the fallback. Two runs in a
    chunk of eight pages are read when the chunk is not transposed."""
    values = np.arange(16 * PAGE, dtype=np.uint8).reshape(8, 2 * PAGE)
    index = np.array([0, 2])

    def write(name: str, **kwargs: object) -> Path:
        path = tmp_path / name
        zarr.create_array(
            path, shape=values.shape, dtype=values.dtype, chunks=(8, PAGE), **kwargs
        )[:] = values
        return path

    np.testing.assert_array_equal(open_strict(write("c.zarr"))[index], values[index])
    path = write("t.zarr", **kwargs)
    with pytest.raises(DiscontiguousArrayError):
        open_strict(path)[index]
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r")
        np.testing.assert_array_equal(z[index], values[index])


# Indices within one shard, so a single chunk item really does get several of them -- spread
# across shards each item gets one index, which is a box and was always supported.
@pytest.mark.parametrize(
    "index",
    [
        # Unsorted: zarr-python reorders the output, so a run's position in the selection is
        # not its position in the output.
        pytest.param(np.array([9, 2]), id="unsorted-rows"),
        # Two array axes: outer and coordinate indexing disagree on what this means.
        pytest.param((np.array([1, 3]), np.array([0, 2])), id="two-array-axes"),
        pytest.param((slice(None), slice(None, None, 2)), id="strided"),
        pytest.param(
            (np.array([0, 3, 6, 9]), slice(None, None, 2)), id="rows-strided-cols"
        ),
    ],
)
def test_unsupported_raises_strictly_but_falls_back_correctly(
    sharded: tuple[Path, np.ndarray], index: object
) -> None:
    path, expected = sharded
    with pytest.raises((DiscontiguousArrayError, UnsupportedVIndexingError)):
        open_strict(path)[index]
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r")
        np.testing.assert_array_equal(z[index], expected[index])


@pytest.mark.skipif(ZARR_3_1, reason="zarr 3.1 raises IndexError on this write itself")
def test_writes_are_not_split(
    sharded: tuple[Path, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A split write would make several read-modify-writes of one chunk race.

    The values alone prove nothing: without strict mode the write falls back to zarr-python
    whatever happens, so this passed identically when writes WERE split. What it asserts is
    that the splitter is never reached. Rows 1, 3 and 4 share a chunk -- the losing case.
    """
    path, expected = sharded
    index = np.array([1, 3, 4])
    monkeypatch.setattr(
        "zarrs.utils.runs_axis",
        lambda *_: pytest.fail("a write reached runs_axis"),
    )
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r+")
        z[index, :] = np.full((len(index), SHAPE[1]), -1.0)

        # Undone before reading back: a READ is meant to reach the splitter.
        monkeypatch.undo()
        expected[index, :] = -1.0
        np.testing.assert_array_equal(z[...], expected)


def test_descending_indices_fall_back_despite_a_contiguous_output(
    sharded_1d: tuple[Path, np.ndarray],
) -> None:
    """Unsorted indices are left to the fallback, even with a contiguous output selection.

    `CoordinateIndexer` sorts only when the chunk-raveled order is wrong, and 7 and 3 both
    live in chunk 0, so `out_selection` comes back `slice(0, 2)` while the indices descend.
    """
    path, expected = sharded_1d
    index = np.array([7, 3])
    with pytest.raises((DiscontiguousArrayError, UnsupportedVIndexingError)):
        open_strict(path).vindex[index]
    with zarr.config.set(ZARRS):
        got = zarr.open_array(path, mode="r").vindex[index]
    np.testing.assert_array_equal(got, expected[index])


def test_a_split_read_is_rejected_without_the_splitter(
    sharded: tuple[Path, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tests above must be exercising the splitter, not passing for some other reason."""
    monkeypatch.setattr("zarrs.utils.runs_axis", lambda *_: None)
    path, _ = sharded
    with pytest.raises(DiscontiguousArrayError):
        open_strict(path)[np.array([0, 3, 4, 5, 17, 30])]


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(np.arange(SHAPE[0]) < 16, id="aligned-to-chunks"),
        pytest.param(np.ones(SHAPE[0], dtype=bool), id="every-row"),
        pytest.param(np.isin(np.arange(SHAPE[0]), [3, 17, 30]), id="scattered"),
        pytest.param(np.zeros(SHAPE[0], dtype=bool), id="no-rows"),
    ],
)
def test_boolean_mask_reads_the_positions_it_marks(
    sharded: tuple[Path, np.ndarray], mask: np.ndarray
) -> None:
    """A mask is not an index array, and casting one is silently wrong.

    `BoolArrayDimIndexer` hands over a BOOLEAN chunk selection with a slice out-selection.
    Cast to int64 it becomes [1, 1, ...] -- non-decreasing, and exactly as long as the
    output slice -- so it passes every eligibility test and reads element 1 once per True.
    Values only, no exception. Masks aligned to chunk boundaries hit it every time.
    """
    path, expected = sharded
    with zarr.config.set(ZARRS):
        got = zarr.open_array(path, mode="r")[mask, :]
    np.testing.assert_array_equal(got, expected[mask, :])


def test_index_array_reads_is_off_by_default(
    sharded: tuple[Path, np.ndarray],
) -> None:
    """Without the option a sorted integer selection is not served, and falls back."""
    path, expected = sharded
    index = np.array([0, 3, 4, 5, 17, 30])
    pipeline = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}
    with zarr.config.set({**pipeline, "codec_pipeline.strict": True}):
        z = zarr.open_array(path, mode="r")
    with pytest.raises(DiscontiguousArrayError):
        z[index]
    with zarr.config.set(pipeline):
        z = zarr.open_array(path, mode="r")
    np.testing.assert_array_equal(z[index], expected[index])


@pytest.mark.parametrize(
    "index",
    [
        # With zarrs 0.23 this raised `RuntimeError: incompatible offset`, with or without a
        # fallback.
        pytest.param((slice(6, 9), np.array([5, 6, 13])), id="slice-cols"),
        pytest.param((np.array([2, 3, 20]), slice(4, 18)), id="rows-slice"),
    ],
)
def test_one_run_per_chunk_is_read_without_the_option(
    sharded: tuple[Path, np.ndarray], index: object
) -> None:
    """Indices that are one run in each chunk are served whether or not the option is set."""
    path, expected = sharded
    pipeline = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}
    with zarr.config.set({**pipeline, "codec_pipeline.strict": True}):
        z = zarr.open_array(path, mode="r")
    np.testing.assert_array_equal(z[index], expected[index])


def test_repeats_are_not_one_run(sharded_1d: tuple[Path, np.ndarray]) -> None:
    """[0, 0, 2] holds as many indices as it spans, but is two runs: not served without the
    option."""
    path, expected = sharded_1d
    pipeline = {"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}
    with zarr.config.set({**pipeline, "codec_pipeline.strict": True}):
        z = zarr.open_array(path, mode="r")
    with pytest.raises((DiscontiguousArrayError, UnsupportedVIndexingError)):
        z[np.array([0, 0, 2])]
    with zarr.config.set(pipeline):
        z = zarr.open_array(path, mode="r")
    np.testing.assert_array_equal(z[np.array([0, 0, 2])], expected[[0, 0, 2]])


def test_writes_of_any_memory_layout_are_served(tmp_path: Path) -> None:
    """A write copies a value that is not C-contiguous, so strict mode serves it."""
    values = np.arange(64.0).reshape(8, 8)
    expected = values.copy()
    expected[:, 1] = values[:, 2]
    with zarr.config.set({**ZARRS, "codec_pipeline.strict": True}):
        z = zarr.create_array(
            tmp_path / "w.zarr", shape=(8, 8), chunks=(4, 4), dtype="f8"
        )
        z[:] = np.asfortranarray(values)
        z[:, 1] = values[:, 2]  # a strided view
        np.testing.assert_array_equal(z[:], expected)


def test_f_order_output_falls_back(sharded: tuple[Path, np.ndarray]) -> None:
    """zarrs writes into C-contiguous output only, so other output falls back."""
    path, expected = sharded
    index = np.array([0, 3, 4, 5, 17, 30])
    with zarr.config.set(ZARRS):
        z = zarr.open_array(path, mode="r", config={"order": "F"})
        np.testing.assert_array_equal(z[index], expected[index])
        np.testing.assert_array_equal(z[2:9], expected[2:9])


def test_items_with_runs_are_refused_on_writes(tmp_path: Path) -> None:
    """An item with runs reads its runs; written, it would write the whole box it spans."""
    z = zarr.create_array(tmp_path / "a.zarr", shape=(8, 4), chunks=(8, 4), dtype="f4")
    impl = CodecPipelineImpl(
        json.dumps(z.metadata.to_dict()), store_config=LocalStore(tmp_path / "a.zarr")
    )
    items = ChunkItem.runs(
        "c/0/0",
        [slice(None), slice(0, 4)],
        [8, 4],
        [slice(0, 3), slice(0, 4)],
        [3, 4],
        0,
        np.array([0, 2, 3]),
    )
    assert len(items) == 1
    with pytest.raises(ValueError, match="for reads only"):
        impl.store_chunks_with_indices(
            items, np.ones((3, 4), dtype="f4"), write_empty_chunks=True
        )
