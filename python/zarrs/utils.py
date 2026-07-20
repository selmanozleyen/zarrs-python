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
    from collections.abc import Iterable
    from types import EllipsisType

    from zarr.abc.store import ByteGetter, ByteSetter
    from zarr.core.array_spec import ArraySpec
    from zarr.core.indexing import SelectorTuple
    from zarr.dtype import ZDType


# adapted from https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ThreadPoolExecutor
def get_max_threads() -> int:
    return (os.cpu_count() or 1) + 4


class DiscontiguousArrayError(Exception):
    pass


class UnsupportedVIndexingError(Exception):
    pass


class FillValueNoneError(Exception):
    pass


# This is a (mostly) copy of the function from zarr.core.indexing that fixes:
#   DeprecationWarning: Conversion of an array with ndim > 0 to a scalar is deprecated
# TODO: Upstream this fix
def make_slice_selection(selection: tuple[np.ndarray | float]) -> list[slice | np.ndarray]:
    ls: list[slice | np.ndarray] = []
    # For a 1-D selection a repeated-index run (all step-0) must stay coordinates
    # (e.g. a[[7,7,7]] wants 3 elements). For a multi-D selection the constant axis
    # of a cartesian advanced index (e.g. the [0,0,0] col of a[[1,2,3],0]) collapses
    # to a slice, which the cartesian product reproduces correctly.
    is_1d = len(selection) == 1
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
                diff = np.diff(dim_selection)
                is_contiguous = (diff == 1).all()
                is_repeated = (diff == 0).all()
                if is_contiguous or (is_repeated and not is_1d):
                    # Contiguous run, or a multi-D cartesian constant axis: collapse
                    # to a slice, keeping the fast contiguous-subset path.
                    ls.append(slice(int(dim_selection[0]), int(dim_selection[-1]) + 1, 1))
                else:
                    # Genuinely non-contiguous (scattered), or a 1-D repeated gather:
                    # keep as coordinates for native vectorized indexing in Rust
                    # (int64, C-contiguous for the numpy->Rust hand-off).
                    ls.append(np.ascontiguousarray(dim_selection, dtype=np.int64))
        else:
            ls.append(dim_selection)
    return ls


def selector_tuple_to_slice_selection(
    selector_tuple: SelectorTuple,
) -> list[slice | np.ndarray]:
    if isinstance(selector_tuple, slice):
        return [selector_tuple]
    # A bare 1-D integer array is a single coordinate dimension (e.g. the scattered
    # OUT positions of an unsorted coordinate read). Wrap it so it is treated as one
    # selector, not iterated element-by-element into many 1-length slices.
    if isinstance(selector_tuple, np.ndarray):
        return make_slice_selection((selector_tuple,))
    if all(isinstance(s, slice) for s in selector_tuple):
        return list(selector_tuple)
    return make_slice_selection(selector_tuple)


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


def _as_axis_indices(sel: slice | np.ndarray) -> np.ndarray:
    if isinstance(sel, slice):
        return np.arange(sel.start or 0, sel.stop, dtype=np.int64)
    return np.ascontiguousarray(sel).ravel()


def _row_gather_run_items(
    chunk_sel: list, out_sel: list
) -> list[tuple[list, list]] | None:
    """Split a per-chunk "gather on ONE axis" selection into contiguous-run SLICE items.

    Handles the 1-D CSR data/indices gather AND the N-D dense row gather
    (``dense[rows]`` -> coords on axis 0, full slices on the other axes). Exactly one
    axis may carry a coordinate array (in the chunk and/or the output selection); the
    rest must be slices, else returns ``None`` (fall back to zarr-python).

    Coalesces maximal runs where BOTH the input index and the output position are
    consecutive, so every emitted item is a pure slice->slice ``ChunkItem``: it takes
    the existing zero-copy ``decode_into`` fast path AND the pipeline parallelizes the
    runs across its threads (like annbatch's ``MultiBasicIndexer``). A single element is
    itself a length-1 slice, so scattered/unsorted/duplicate selections are still
    expressed purely as slices -- no coarse per-shard item, no serial run loop, no
    manual scatter.
    """
    coord_axes = {i for i, s in enumerate(chunk_sel) if isinstance(s, np.ndarray)}
    coord_axes |= {i for i, s in enumerate(out_sel) if isinstance(s, np.ndarray)}
    if len(coord_axes) != 1:
        return None  # >1 advanced axis (true N-D vindex) -> fall back
    ax = next(iter(coord_axes))
    if ax >= len(chunk_sel) or ax >= len(out_sel):
        return None  # dimensionality mismatch (e.g. a dropped int axis)
    c = _as_axis_indices(chunk_sel[ax])
    o = _as_axis_indices(out_sel[ax])
    n = len(c)
    if n == 0 or len(o) != n:
        return None
    # Break a run wherever input OR output stops being consecutive -> both ends are
    # contiguous ranges on this axis, i.e. plain slices.
    breaks = np.flatnonzero((np.diff(c) != 1) | (np.diff(o) != 1)) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    items: list[tuple[list, list]] = []
    for s, e in zip(starts, ends):
        s, e = int(s), int(e)
        chunk_item = list(chunk_sel)
        out_item = list(out_sel)
        chunk_item[ax] = slice(int(c[s]), int(c[e - 1]) + 1)
        out_item[ax] = slice(int(o[s]), int(o[e - 1]) + 1)
        items.append((chunk_item, out_item))
    return items


def make_chunk_info_for_rust_with_indices(
    batch_info: Iterable[
        tuple[ByteGetter | ByteSetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
    ],
    drop_axes: tuple[int, ...],
    shape: tuple[int, ...],
    *,
    allow_coords: bool = True,
) -> RustChunkInfo:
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

        # Native vectorized (coordinate) indexing: a non-contiguous integer
        # selection is kept as an int64 array by `make_slice_selection`. For 1-D
        # arrays (the CSR `data`/`indices` gather) hand the coordinates straight
        # to the Rust pipeline. Higher-dimensional coordinate selections are not
        # supported natively and fall back to zarr-python.
        chunk_has_coords = any(
            isinstance(s, np.ndarray) for s in chunk_selection_as_slices
        )
        out_has_coords = any(isinstance(s, np.ndarray) for s in out_selection_as_slices)
        if chunk_has_coords or out_has_coords:
            if (
                allow_coords
                and os.environ.get("ZARRS_VINDEX_COARSE") == "1"
                and len(chunk_selection_as_slices) == 1
                and len(out_selection_as_slices) == 1
                and len(shape) == 1
            ):
                # OLD 1-D path (kept for the controlled A/B toggle): one coarse
                # coordinate item per shard, runs decoded serially in Rust.
                chunk_info_with_indices.append(
                    ChunkItem(
                        key=byte_getter.path,
                        chunk_subset=chunk_selection_as_slices,
                        chunk_shape=chunk_spec.shape,
                        subset=out_selection_as_slices,
                        shape=list(shape),
                    )
                )
                continue
            # Gather on ONE axis (1-D CSR data/indices, or N-D dense row gather):
            # emit one pure-slice item per contiguous run so the pipeline parallelizes
            # them and each takes the fast decode_into path. Restricted to the clean
            # gather signature -- no dropped (integer) axes, and chunk/out/array
            # dimensionalities all agree; anything else (int-drop, broadcast N-D vindex)
            # falls back. None => not this pattern.
            run_items = None
            if (
                allow_coords
                and not drop_axes
                and len(chunk_selection_as_slices)
                == len(out_selection_as_slices)
                == len(shape)
            ):
                run_items = _row_gather_run_items(
                    chunk_selection_as_slices, out_selection_as_slices
                )
            if run_items is None:
                raise UnsupportedVIndexingError(
                    "coordinate indexing pattern not supported natively"
                )
            for chunk_sub, sub in run_items:
                chunk_info_with_indices.append(
                    ChunkItem(
                        key=byte_getter.path,
                        chunk_subset=chunk_sub,
                        chunk_shape=chunk_spec.shape,
                        subset=sub,
                        shape=list(shape),
                    )
                )
            continue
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
