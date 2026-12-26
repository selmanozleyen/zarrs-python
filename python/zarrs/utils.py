from __future__ import annotations

import math
import mmap
import operator
import os
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING, Any

import numpy as np
from zarr.core.indexing import is_integer

from zarrs._internal import ChunkItem

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import EllipsisType

    from zarr.abc.store import ByteGetter, ByteSetter
    from zarr.core.array_spec import ArraySpec
    from zarr.core.indexing import SelectorTuple
    from zarr.dtype import ZDType

    BatchInfo = Iterable[
        tuple[ByteGetter | ByteSetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
    ]


# adapted from https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ThreadPoolExecutor
def get_max_threads() -> int:
    return (os.cpu_count() or 1) + 4


class DiscontiguousArrayError(Exception):
    """A selection is not contiguous (e.g. a step size > 1), so the Rust pipeline can’t handle it.

    Only raised with ``codec_pipeline.strict``, otherwise zarrs falls back to the Python pipeline.
    """


class UnsupportedVIndexingError(Exception):
    """A vectorized (fancy) indexing selection can’t be expressed as slices for the Rust pipeline.

    Only raised with ``codec_pipeline.strict``, otherwise zarrs falls back to the Python pipeline.
    """


class FillValueNoneError(Exception):
    pass


# `isinstance(x, np.ndarray)` as a function of `x`, for `map`
_is_ndarray = np.ndarray.__instancecheck__


def _has_array(selection: SelectorTuple) -> bool:
    """Does the selection hold an index array or a mask?"""
    if isinstance(selection, tuple):
        # `map` rather than a generator, which takes about twice as long: this runs for every
        # chunk of every read.
        return any(map(_is_ndarray, selection))
    return isinstance(selection, np.ndarray)


def _as_int64(selection: SelectorTuple) -> SelectorTuple:
    """The selection with its index arrays and masks as int64 positions."""
    if isinstance(selection, tuple):
        return tuple(map(_as_int64, selection))
    if not isinstance(selection, np.ndarray):
        return selection
    # A boolean mask is not an index array; its positions are what it means.
    if selection.dtype.kind == "b":
        return np.flatnonzero(selection).astype(np.int64, copy=False)
    # "f" is required: zarr 3.1 to 3.3 hand over a uint64 selection as float64, because
    # they subtract an int64 chunk offset.
    if selection.dtype.kind not in "iuf":
        raise DiscontiguousArrayError(selection.dtype)
    return selection.astype(np.int64, copy=False)


def _as_int64_batch_info(batch_info: BatchInfo) -> BatchInfo:
    """The batch with its index arrays and masks as int64 positions, lazily."""
    for entry in batch_info:
        byte_getter, chunk_spec, chunk_sel, out_sel, is_complete = entry
        if _has_array(chunk_sel) or _has_array(out_sel):
            entry = (
                byte_getter,
                chunk_spec,
                _as_int64(chunk_sel),
                _as_int64(out_sel),
                is_complete,
            )
        yield entry


# This is a (mostly) copy of the function from zarr.core.indexing that fixes:
#   DeprecationWarning: Conversion of an array with ndim > 0 to a scalar is deprecated
# TODO: Upstream this fix
def make_slice_selection(selection: tuple[np.ndarray | float]) -> list[slice]:
    ls: list[slice] = []
    for dim_selection in selection:
        if is_integer(dim_selection):
            ls.append(slice(int(dim_selection), int(dim_selection) + 1, 1))
        elif isinstance(dim_selection, np.ndarray):
            dim_selection = dim_selection.ravel()
            if len(dim_selection) == 1:
                ls.append(
                    slice(int(dim_selection.item()), int(dim_selection.item()) + 1, 1)
                )
            else:
                # Callers must normalise to int64 first: an unsigned diff wraps a decrease into +1.
                steps = dim_selection[1:] - dim_selection[:-1]
                if (steps != 1).any() and (steps != 0).any():
                    raise DiscontiguousArrayError(steps)
                ls.append(slice(int(dim_selection[0]), int(dim_selection[-1]) + 1, 1))
        else:
            ls.append(dim_selection)
    return ls


def selector_tuple_to_slice_selection(selector_tuple: SelectorTuple) -> list[slice]:
    if isinstance(selector_tuple, slice):
        return [selector_tuple]
    if all(isinstance(s, slice) for s in selector_tuple):
        return list(selector_tuple)
    return make_slice_selection(selector_tuple)


def _as_selector_tuples(
    chunk_selection: SelectorTuple, out_selection: SelectorTuple
) -> tuple[tuple, tuple]:
    """Both selections as tuples."""
    return (
        chunk_selection if isinstance(chunk_selection, tuple) else (chunk_selection,),
        out_selection if isinstance(out_selection, tuple) else (out_selection,),
    )


def _is_sorted_integer_axis(indices: Any, out_axis_sel: Any) -> bool:
    """Is this one sorted 1-D integer axis written to a contiguous output slice?"""
    return (
        isinstance(indices, np.ndarray)
        and indices.ndim == 1
        # Non-decreasing only, the selections this path is for: unsorted indices are left to
        # the fallback. `ChunkItem.runs` cuts indices in any order, but the bounds check in
        # `runs_axis` reads the extremes at the ends.
        and not (indices[1:] < indices[:-1]).any()
        and isinstance(out_axis_sel, slice)
        and out_axis_sel.step in (None, 1)
    )


def _output_run_matches(indices: np.ndarray, out_axis_sel: slice) -> bool:
    """Does the output slice hold exactly one element per index."""
    start = out_axis_sel.start or 0
    return out_axis_sel.stop - start == indices.size


def _runs_fall_back(
    chunk_sel: tuple, axis: int, steps: np.ndarray, chunk_spec: ArraySpec
) -> bool:
    """Are the runs of a chunk better left to the fallback, which reads whole chunks?

    The runs are read as one list of boxes, which fills the output in order only if every
    axis before `axis` reads one element; otherwise each run would be read on its own,
    decoding the same data again. And each run costs a box of work, which stays small next
    to reading the chunk only while the runs average a page of the chunk or more each. A
    repeated index starts a new run.
    """
    if any(
        len(range(*sel.indices(n))) != 1
        for sel, n in zip(chunk_sel[:axis], chunk_spec.shape, strict=False)
    ):
        return True
    runs = 1 + np.count_nonzero(steps != 1)
    itemsize = chunk_spec.dtype.to_native_dtype().itemsize
    return runs * mmap.PAGESIZE > math.prod(chunk_spec.shape) * itemsize


def runs_axis(
    chunk_selection: SelectorTuple,
    out_selection: SelectorTuple,
    chunk_shape: tuple[int, ...],
) -> int | None:
    """The axis along which a chunk's selection is read as runs of consecutive indices.

    That is a selection with one sorted integer-array axis, written to a contiguous output
    slice, whose other axes are slices of the chunk and of the output. `None` for anything
    else. Only one array axis is split: with two, outer and coordinate indexing disagree on
    what the selection means.

    Raises `DiscontiguousArrayError` for such a selection that is not served -- a slice with
    a step, or an index outside the chunk -- so the read falls back.
    """
    chunk_sel, out_sel = _as_selector_tuples(chunk_selection, out_selection)
    array_axes = [
        axis for axis, sel in enumerate(chunk_sel) if isinstance(sel, np.ndarray)
    ]
    # Equal arity means no axis was dropped, so chunk axis `axis` is output axis `axis`.
    if len(array_axes) != 1 or len(chunk_sel) != len(out_sel):
        return None
    (axis,) = array_axes
    indices = chunk_sel[axis]
    out_axis_sel = out_sel[axis]
    # The selections of the other axes, of the chunk and of the output.
    other_sels = [
        sel
        for i, sels in enumerate(zip(chunk_sel, out_sel))
        if i != axis
        for sel in sels
    ]
    if not _is_sorted_integer_axis(indices, out_axis_sel) or not all(
        isinstance(sel, slice) for sel in other_sels
    ):
        return None
    if any(sel.step not in (None, 1) for sel in other_sels):
        raise DiscontiguousArrayError("Step size greater than 1 is not supported")
    # An index outside the chunk is not a run of it, so the read falls back. zarr versions
    # with zarr-developers/zarr-python#4285 hand over a negative index for descending
    # unsigned indices. The indices are sorted, so the ends are the extremes; an empty
    # array has none.
    if indices.size and (indices[0] < 0 or indices[-1] >= chunk_shape[axis]):
        raise DiscontiguousArrayError(indices)
    if not _output_run_matches(indices, out_axis_sel):
        return None
    return axis


def resulting_shape_from_index(
    array_shape: tuple[int, ...],
    index_tuple: tuple[int | slice | EllipsisType | np.ndarray],
    drop_axes: tuple[int, ...],
    *,
    pad: bool,
) -> tuple[int, ...]:
    result_shape = []
    advanced_index_shapes = [
        idx.shape for idx in index_tuple if isinstance(idx, np.ndarray)
    ]
    basic_shape_index = 0

    # Broadcast all advanced indices, if any
    if advanced_index_shapes:
        result_shape += np.broadcast_shapes(*advanced_index_shapes)
        # Consume dimensions from array_shape
        basic_shape_index += len(advanced_index_shapes)

    # Process each remaining index in index_tuple
    for idx in index_tuple:
        if isinstance(idx, int):
            # Integer index reduces dimension, so skip this dimension in array_shape
            basic_shape_index += 1
        elif isinstance(idx, slice):
            if idx.step is not None and idx.step > 1:
                raise DiscontiguousArrayError(
                    "Step size greater than 1 is not supported"
                )
            # Slice keeps dimension, adjust size accordingly
            start, stop, _ = idx.indices(array_shape[basic_shape_index])
            result_shape.append(stop - start)
            basic_shape_index += 1
        elif idx is Ellipsis:
            # Calculate number of dimensions that Ellipsis should fill
            num_to_fill = len(array_shape) - len(index_tuple) + 1
            result_shape += array_shape[
                basic_shape_index : basic_shape_index + num_to_fill
            ]
            basic_shape_index += num_to_fill
        elif not isinstance(idx, np.ndarray):
            raise ValueError(f"Invalid index type: {type(idx)}")

    # Step 4: Append remaining dimensions from array_shape if fewer indices were used
    if basic_shape_index < len(array_shape) and pad:
        result_shape += array_shape[basic_shape_index:]

    return tuple(size for idx, size in enumerate(result_shape) if idx not in drop_axes)


def prod_op(x: Iterable[int]) -> int:
    return reduce(operator.mul, x, 1)


def get_shape_for_selector(
    selector_tuple: SelectorTuple,
    shape: tuple[int, ...],
    *,
    pad: bool,
    drop_axes: tuple[int, ...] = (),
) -> tuple[int, ...]:
    if isinstance(selector_tuple, slice | np.ndarray):
        return resulting_shape_from_index(
            shape,
            (selector_tuple,),
            drop_axes,
            pad=pad,
        )
    return resulting_shape_from_index(shape, selector_tuple, drop_axes, pad=pad)


def get_implicit_fill_value(dtype: ZDType, fill_value: Any) -> Any:
    if fill_value is None:
        fill_value = dtype.default_scalar()
    return fill_value


@dataclass(frozen=True)
class RustChunkInfo:
    chunk_info_with_indices: list[ChunkItem]
    write_empty_chunks: bool


def chunk_info_for_write(
    batch_info: BatchInfo,
    drop_axes: tuple[int, ...],
    shape: tuple[int, ...],
) -> RustChunkInfo:
    """Describe a write batch to Rust, one item per entry.

    Never split: two items on one chunk key make the read-modify-writes race.
    """
    return _chunk_items(_as_int64_batch_info(batch_info), drop_axes, shape)


def chunk_info_for_read(
    batch_info: BatchInfo,
    drop_axes: tuple[int, ...],
    shape: tuple[int, ...],
    *,
    index_array_reads: bool = False,
) -> RustChunkInfo:
    """Describe a read batch to Rust.

    A sorted integer-array axis (see `runs_axis`) is read as runs of consecutive indices,
    which Rust cuts (`ChunkItem.runs`) in one call per chunk. Without `index_array_reads`,
    only a chunk whose indices are one run is read this way -- the consecutive indices that
    are always served -- and any other is not served, so the read falls back. With it, a
    chunk's runs are read as one list of boxes, unless that does not pay (see
    `_runs_fall_back`); then the whole read falls back.
    """
    runs: list[ChunkItem] = []
    rest: list[tuple[ByteGetter, ArraySpec, SelectorTuple, SelectorTuple, bool]] = []
    for entry in batch_info:
        byte_getter, chunk_spec, chunk_selection, out_selection, is_complete = entry
        # zarr selects output positions with an array only for a chunk selected with one.
        if not _has_array(chunk_selection):
            rest.append(entry)
            continue
        chunk_selection = _as_int64(chunk_selection)
        out_selection = _as_int64(out_selection)
        entry = (byte_getter, chunk_spec, chunk_selection, out_selection, is_complete)
        chunk_sel, out_sel = _as_selector_tuples(chunk_selection, out_selection)
        axis = runs_axis(chunk_sel, out_sel, chunk_spec.shape)
        if axis is None:
            rest.append(entry)
            continue
        indices = chunk_sel[axis]
        if not indices.size:
            continue  # nothing of this chunk is read
        steps = np.diff(indices)
        if not (steps == 1).all() and (
            not index_array_reads or _runs_fall_back(chunk_sel, axis, steps, chunk_spec)
        ):
            raise DiscontiguousArrayError(indices)
        runs.extend(
            ChunkItem.runs(
                key=byte_getter.path,
                # Along `axis` the whole chunk, which Rust cuts into the runs.
                chunk_subset=[
                    slice(None) if i == axis else sel for i, sel in enumerate(chunk_sel)
                ],
                chunk_shape=chunk_spec.shape,
                subset=list(out_sel),
                shape=list(shape),
                axis=axis,
                indices=indices,
            )
        )
    rest_info = _chunk_items(rest, drop_axes, shape)
    if not runs:
        return rest_info
    return RustChunkInfo(
        rest_info.chunk_info_with_indices + runs, rest_info.write_empty_chunks
    )


def _chunk_items(
    batch_info: BatchInfo,
    drop_axes: tuple[int, ...],
    shape: tuple[int, ...],
) -> RustChunkInfo:
    """One ChunkItem per batch entry."""
    is_constant = shape == ()
    chunk_info_with_indices: list[ChunkItem] = []
    write_empty_chunks: bool = True
    for (
        byte_getter,
        chunk_spec,
        chunk_selection,
        out_selection,
        _,
    ) in batch_info:
        write_empty_chunks = chunk_spec.config.write_empty_chunks
        chunk_drop_axes = drop_axes  # per chunk: axes detected below must not leak into the next chunk
        # Convert the selector tuples to ones that only have slices i.e., `i: int` replaced by slice(i, i+1)
        out_selection_as_slices = selector_tuple_to_slice_selection(out_selection)
        chunk_selection_as_slices = selector_tuple_to_slice_selection(chunk_selection)
        # Because `chunk_selection_as_slices` contains only slices, certain types of vindex-ing are not going to be able to be processed by the zarrs pipeline.
        # Thus we get the shapes of the input selector and the the converted-to-slices selector to check if they differ.
        # If they differ, then the indexing operation is not supported because it is not describe-able as slices.
        shape_chunk_selection_slices = get_shape_for_selector(
            tuple(chunk_selection_as_slices),
            chunk_spec.shape,
            pad=True,
            drop_axes=chunk_drop_axes,
        )
        shape_chunk_selection = get_shape_for_selector(
            chunk_selection, chunk_spec.shape, pad=True, drop_axes=chunk_drop_axes
        )
        if (chunk_size := prod_op(shape_chunk_selection)) != prod_op(
            shape_chunk_selection_slices
        ):
            raise UnsupportedVIndexingError(
                f"{shape_chunk_selection} != {shape_chunk_selection_slices}"
            )
        if not is_constant and chunk_size > prod_op(shape):
            raise IndexError(
                f"the size of the chunk subset {shape_chunk_selection} and input/output subset {shape} are incompatible"
            )
        io_array_shape = list(shape)
        out_selection_expanded = out_selection_as_slices
        # We need to have io_array_shape and out_selection_expanded with dimensionalities matching that of the underlying array.
        # `drop_axes`` is only triggered via fancy outer-indexing because applying `chunk_selection_as_slices` to the chunk array would not drop a dimension that the out-array thinks should be dropped, thus that dimension needs to be indicated.
        # However, other indexing operations can silently drop a dimension on input to match the output, like `z[1, ...]`.
        # In other words, applying the `chunk_selection_as_slices` to a chunk array would drop a dimension, but `out_selection` already encodes this dropped dimension because zarr-python constructs the out-array missing the dimension.
        # So if we detect that a dimension has been dropped silently like this after converting to slices, we update to handle the dropped dimension.
        scs_iter = iter(shape_chunk_selection)
        scs_current = next(scs_iter, None)
        for idx_shape, shape_chunk_from_slices in enumerate(
            shape_chunk_selection_slices
        ):
            # Detect if this dimension has been dropped on the io_array i.e., shape_chunk_selection has been exhausted so there is an extra 1-sized dimension at the end or has a mismatch with the "full" chunk shape `shape_chunk_selection_slices`.
            if shape_chunk_from_slices == 1 != scs_current:
                chunk_drop_axes += (idx_shape,)
            else:
                scs_current = next(scs_iter, None)
        if chunk_drop_axes:
            for axis in chunk_drop_axes:
                io_array_shape.insert(axis, 1)
                out_selection_expanded.insert(axis, slice(0, 1))
        chunk_info_with_indices.append(
            ChunkItem(
                key=byte_getter.path,
                chunk_subset=chunk_selection_as_slices,
                chunk_shape=chunk_spec.shape,
                subset=out_selection_expanded,
                shape=io_array_shape,
            )
        )
    return RustChunkInfo(chunk_info_with_indices, write_empty_chunks)
