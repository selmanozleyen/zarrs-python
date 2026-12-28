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
    """A selection is not contiguous (e.g. a step size > 1), so the Rust pipeline can’t handle it.

    Only raised with ``codec_pipeline.strict``, otherwise zarrs falls back to the Python pipeline.
    """


class UnsupportedVIndexingError(Exception):
    """A vectorized (fancy) indexing selection can’t be expressed as slices for the Rust pipeline.

    Only raised with ``codec_pipeline.strict``, otherwise zarrs falls back to the Python pipeline.
    """


class FillValueNoneError(Exception):
    pass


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
                diff = np.diff(dim_selection)
                if (diff != 1).any() and (diff != 0).any():
                    raise DiscontiguousArrayError(diff)
                ls.append(slice(dim_selection[0], dim_selection[-1] + 1, 1))
        else:
            ls.append(dim_selection)
    return ls


def selector_tuple_to_slice_selection(selector_tuple: SelectorTuple) -> list[slice]:
    if isinstance(selector_tuple, slice):
        return [selector_tuple]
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
    coalescing: tuple[int, int] | None = None


def _make_indexed_chunk_item(
    key: str,
    chunk_shape: tuple[int, ...],
    shape: tuple[int, ...],
    chunk_selection: SelectorTuple,
    out_selection: SelectorTuple,
) -> ChunkItem | None:
    """Pass one index vector and its output locations to the whole-chunk reader."""
    source = (
        chunk_selection if isinstance(chunk_selection, tuple) else (chunk_selection,)
    )
    axes = [i for i, v in enumerate(source) if isinstance(v, np.ndarray)]
    if len(axes) != 1:
        return None
    src = list(source)
    dst = list(out_selection) if isinstance(out_selection, tuple) else [out_selection]
    if len(src) != len(dst) or len(src) != len(shape) or len(src) != len(chunk_shape):
        return None
    axis = axes[0]
    indices = src[axis]
    if indices.ndim != 1 or indices.dtype.kind not in "iub":
        return None
    if indices.dtype.kind == "b":
        indices = np.flatnonzero(indices)
    src[axis] = indices.astype(np.int64, copy=not indices.flags.aligned)
    if isinstance(dst[axis], np.ndarray):
        positions = dst[axis]
        if positions.ndim != 1 or positions.dtype.kind not in "iu":
            return None
        dst[axis] = positions.astype(np.int64, copy=not positions.flags.aligned)
    for selector in (src, dst):
        for dim, part in enumerate(selector):
            if dim == axis and isinstance(part, np.ndarray):
                continue
            if not isinstance(part, slice) or part.step not in (None, 1):
                return None
    try:
        return ChunkItem(key, src, chunk_shape, dst, shape)
    except IndexError as err:
        # Some zarr versions emit invalid chunk-relative unsigned indices.
        raise DiscontiguousArrayError(str(err)) from err


def make_chunk_info_for_rust_with_indices(
    batch_info: Iterable[
        tuple[ByteGetter | ByteSetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
    ],
    drop_axes: tuple[int, ...],
    shape: tuple[int, ...],
    *,
    indexed_reads: bool = False,
) -> RustChunkInfo:
    is_constant = shape == ()
    chunk_info_with_indices: list[ChunkItem] = []
    write_empty_chunks: bool = True
    read_config = None
    has_index = False
    first_shape = None
    for (
        byte_getter,
        chunk_spec,
        chunk_selection,
        out_selection,
        _,
    ) in batch_info:
        write_empty_chunks = chunk_spec.config.write_empty_chunks
        if indexed_reads:
            read_config = chunk_spec.config
        if indexed_reads and not drop_axes:
            item = _make_indexed_chunk_item(
                byte_getter.path,
                chunk_spec.shape,
                shape,
                chunk_selection,
                out_selection,
            )
            if item is not None:
                if chunk_info_with_indices and not has_index:
                    raise DiscontiguousArrayError("mixed selection")
                has_index = True
                chunk_info_with_indices.append(item)
                continue
        if has_index:
            raise DiscontiguousArrayError("mixed selection")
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
        # Explicit scalar selectors identify dropped axes even if an adjacent
        # slice also has length one in a boundary chunk.
        if not drop_axes and isinstance(chunk_selection, tuple):
            chunk_drop_axes = tuple(
                axis for axis, part in enumerate(chunk_selection) if is_integer(part)
            )
        if not chunk_drop_axes and len(shape_chunk_selection_slices) != len(
            shape_chunk_selection
        ):
            # Legacy advanced indexers can also squeeze singletons.
            dims = iter(shape_chunk_selection)
            current = next(dims, None)
            for axis, extent in enumerate(shape_chunk_selection_slices):
                if extent == 1 != current:
                    chunk_drop_axes += (axis,)
                else:
                    current = next(dims, None)
        # A scalar write broadcasts from shape (). Only restore axes on buffers.
        if chunk_drop_axes and (indexed_reads or not is_constant):
            for axis in chunk_drop_axes:
                io_array_shape.insert(axis, 1)
                out_selection_expanded.insert(axis, slice(0, 1))
        if indexed_reads:
            if len(out_selection_expanded) != len(io_array_shape):
                raise UnsupportedVIndexingError("inconsistent output rank")
            if first_shape is None:
                first_shape = io_array_shape
            elif first_shape != io_array_shape:
                raise UnsupportedVIndexingError("inconsistent output dimensions")
        chunk_info_with_indices.append(
            ChunkItem(
                key=byte_getter.path,
                chunk_subset=chunk_selection_as_slices,
                chunk_shape=chunk_spec.shape,
                subset=out_selection_expanded,
                shape=io_array_shape,
            )
        )

    coalescing = None
    if read_config is not None:
        # Older zarr releases lack these per-array settings.
        gap = getattr(read_config, "sharding_coalesce_max_gap_bytes", None)
        limit = getattr(read_config, "sharding_coalesce_max_bytes", None)
        if gap is not None and limit is not None:
            coalescing = (gap, limit)
    return RustChunkInfo(chunk_info_with_indices, write_empty_chunks, coalescing)
