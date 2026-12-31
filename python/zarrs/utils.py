from __future__ import annotations

import operator
import os
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING, Any

import numpy as np
from zarr.core.indexing import is_integer

from zarrs._internal import ChunkItem

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from types import EllipsisType

    from zarr.abc.store import ByteGetter, ByteSetter
    from zarr.core.array_spec import ArraySpec
    from zarr.core.indexing import SelectorTuple
    from zarr.dtype import ZDType

    RowRun = tuple[int, int, int]  # source start, output start, length
    OutputCopy = tuple[tuple[slice, ...], tuple[slice, ...]]
    BatchInfo = Iterable[
        tuple[ByteGetter | ByteSetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
    ]


# adapted from https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ThreadPoolExecutor
def get_max_threads() -> int:
    return (os.cpu_count() or 1) + 4


class DiscontiguousArrayError(Exception):
    pass


class UnsupportedVIndexingError(Exception):
    pass


class FillValueNoneError(Exception):
    pass


def _as_int64_batch_info(batch_info: BatchInfo) -> BatchInfo:
    """Normalise the batch's array indices to int64 positions, lazily."""

    def cast(sel: SelectorTuple) -> SelectorTuple:
        if isinstance(sel, np.ndarray):
            # A boolean mask is not an index array; its positions are what it means.
            if sel.dtype.kind == "b":
                return np.flatnonzero(sel).astype(np.int64, copy=False)
            # "f" is required: a uint64 selection arrives as float64 (uint64 - int64 promotes).
            if sel.dtype.kind not in "iuf":
                raise DiscontiguousArrayError(sel.dtype)
            return sel.astype(np.int64, copy=False)
        if isinstance(sel, tuple) and any(isinstance(s, np.ndarray) for s in sel):
            return tuple(map(cast, sel))
        return sel

    return (
        (byte_getter, chunk_spec, cast(chunk_sel), cast(out_sel), is_complete)
        for byte_getter, chunk_spec, chunk_sel, out_sel, is_complete in batch_info
    )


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


def split_selection_runs(
    chunk_selection: SelectorTuple,
    out_selection: SelectorTuple,
    copies: list[OutputCopy],
    chunk_shape: tuple[int, ...] | None = None,
    out_shape: tuple[int, ...] | None = None,
) -> Iterator[tuple[SelectorTuple, SelectorTuple]]:
    """Yield reads for distinct rows and record output copies for repeats."""
    chunk_sel, out_sel = _as_selector_tuples(chunk_selection, out_selection)
    axes = [i for i, sel in enumerate(chunk_sel) if isinstance(sel, np.ndarray)]
    # Two array axes can mean either coordinate or outer indexing.
    if len(axes) != 1 or len(chunk_sel) != len(out_sel):
        yield chunk_selection, out_selection
        return
    (axis,) = axes
    indices, output = chunk_sel[axis], out_sel[axis]
    if indices.ndim != 1 or any(
        not isinstance(sel, slice) for i, sel in enumerate(out_sel) if i != axis
    ):
        yield chunk_selection, out_selection
        return
    if not indices.size:
        return

    # Rust's disjoint output views require a different slot for each occurrence,
    # even when several occurrences read the same source row.
    positions = None
    offset = 0
    if isinstance(output, slice) and output.step in (None, 1):
        offset = int(output.start or 0)
        if output.stop != offset + indices.size:
            raise DiscontiguousArrayError(output)
        first, last = offset, offset + indices.size - 1
    elif isinstance(output, np.ndarray) and output.shape == indices.shape:
        positions = output
        ordered = (
            positions if (positions[1:] >= positions[:-1]).all() else np.sort(positions)
        )
        if (ordered[1:] == ordered[:-1]).any():
            raise DiscontiguousArrayError(output)
        first, last = ordered[0], ordered[-1]
    else:
        yield chunk_selection, out_selection
        return
    if first < 0 or (out_shape is not None and last >= out_shape[axis]):
        raise DiscontiguousArrayError(output)

    # zarr groups by chunk, but the rows inside each chunk may still be unordered.
    if (indices[1:] < indices[:-1]).any():
        order = np.argsort(indices, kind="stable")
        indices = indices[order]
        positions = order + offset if positions is None else positions[order]
    if indices[0] < 0 or (chunk_shape is not None and indices[-1] >= chunk_shape[axis]):
        raise DiscontiguousArrayError(indices)

    breaks = indices[1:] != indices[:-1] + 1
    if positions is not None:
        breaks |= positions[1:] != positions[:-1] + 1

    def runs() -> Iterator[RowRun]:
        start = 0
        for end in np.append(np.flatnonzero(breaks) + 1, indices.size):
            stop = int(end)
            dst = offset + start if positions is None else int(positions[start])
            yield int(indices[start]), dst, stop - start
            start = stop

    yield from _distinct_runs(runs(), chunk_sel, out_sel, axis, copies)


def _distinct_runs(
    runs: Iterable[RowRun],
    chunk_sel: tuple,
    out_sel: tuple,
    axis: int,
    copies: list[OutputCopy],
) -> Iterator[tuple[SelectorTuple, SelectorTuple]]:
    """Read the union of source runs in start order. Copy overlaps in plan order."""

    def box(selection, start, size):
        return (*selection[:axis], slice(start, start + size), *selection[axis + 1 :])

    src_start = dst_start = size = 0
    next_src = next_dst = -1
    for src, dst, length in runs:
        if src < next_src:
            shared = min(next_src - src, length)
            # The last run covers this prefix, possibly via an earlier copy.
            first = next_dst - (next_src - src)
            copies.append((box(out_sel, first, shared), box(out_sel, dst, shared)))
            if shared == length:
                continue
            src += shared
            dst += shared
            length -= shared
        if src != next_src or dst != next_dst:
            if next_src >= 0:
                yield box(chunk_sel, src_start, size), box(out_sel, dst_start, size)
            src_start, dst_start = src, dst
        next_src, next_dst = src + length, dst + length
        size = next_src - src_start
    if next_src >= 0:
        yield box(chunk_sel, src_start, size), box(out_sel, dst_start, size)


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
) -> tuple[RustChunkInfo, list[OutputCopy]]:
    """Plan distinct reads and the copies to make once those reads finish."""
    copies: list[OutputCopy] = []
    groups = {}
    boxes = []
    for getter, spec, source, target, complete in _as_int64_batch_info(batch_info):
        src, dst = _as_selector_tuples(source, target)
        # Match only rectangles with the same storage and trailing selections.
        # A single slice already is a run. Keep its description compact.
        if (
            not drop_axes
            and len(src) == len(dst) == len(shape) == len(spec.shape)
            and src
            and all(isinstance(s, slice) and s.step in (None, 1) for s in (*src, *dst))
        ):
            start, end, _ = src[0].indices(spec.shape[0])
            dest, stop, _ = dst[0].indices(shape[0])
            if end > start and end - start == stop - dest:
                tail = tuple((s.start, s.stop) for s in (*src[1:], *dst[1:]))
                key = (id(getter.store), getter.path, spec.shape, tail)
                if key not in groups:
                    groups[key] = (getter, spec, src, dst, [])
                runs = groups[key][-1]
                runs.append((start, dest, end - start))
                continue
        for source_box, output_box in split_selection_runs(
            source, target, copies, spec.shape, shape
        ):
            boxes.append((getter, spec, source_box, output_box, complete))

    for getter, spec, src, dst, runs in groups.values():
        if len(runs) > 1:
            runs.sort(key=operator.itemgetter(0))
        for source_box, output_box in _distinct_runs(runs, src, dst, 0, copies):
            boxes.append((getter, spec, source_box, output_box, False))
    return _chunk_items(boxes, drop_axes, shape), copies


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
            drop_axes=drop_axes,
        )
        shape_chunk_selection = get_shape_for_selector(
            chunk_selection, chunk_spec.shape, pad=True, drop_axes=drop_axes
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
                drop_axes += (idx_shape,)
            else:
                scs_current = next(scs_iter, None)
        if drop_axes:
            for axis in drop_axes:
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
