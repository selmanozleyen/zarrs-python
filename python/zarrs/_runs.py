"""Lower a single integer axis to pairs of source and output slices."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from ._internal import ChunkItem
from .utils import DiscontiguousArrayError, UnsupportedVIndexingError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from zarr.abc.store import ByteGetter
    from zarr.core.array_spec import ArraySpec
    from zarr.core.indexing import SelectorTuple

# Other axes identify an output rectangle. Its indexed axis may contain
# several intervals, including intervals filled by different chunks.
_Intervals = list[tuple[int, int]]
_Outputs = dict[tuple[tuple[int, int], ...], _Intervals]


def _check_outputs(outputs: _Outputs) -> None:
    def check(intervals: _Intervals) -> None:
        intervals.sort()
        if any(a[1] > b[0] for a, b in pairwise(intervals)):
            raise UnsupportedVIndexingError("overlapping indexed outputs")

    # Orthogonal chunks form a grid. Along each other axis, intervals must
    # either coincide exactly or be disjoint.
    for spans in zip(*outputs, strict=True):
        check(list(set(spans)))
    for intervals in outputs.values():
        check(intervals)


def read_runs(
    batch: Sequence[tuple[ByteGetter, ArraySpec, SelectorTuple, SelectorTuple, bool]],
    out: np.ndarray,
) -> list[ChunkItem] | None:
    """Return None for ordinary selections handled by the existing translator."""
    if not batch:
        return None
    selection = batch[0][2]
    first = selection if isinstance(selection, tuple) else (selection,)
    axes = [i for i, part in enumerate(first) if isinstance(part, np.ndarray)]
    if len(axes) != 1:
        return None
    axis = axes[0]
    items = []
    outputs: _Outputs = {}
    for getter, spec, source, output, _ in batch:
        src = list(source) if isinstance(source, tuple) else [source]
        dst = list(output) if isinstance(output, tuple) else [output]
        if not len(src) == len(dst) == len(spec.shape) == out.ndim or axis >= len(src):
            return None
        if not isinstance(src[axis], np.ndarray):
            return None
        rect = []
        for i, (a, b) in enumerate(zip(src, dst, strict=True)):
            if i == axis:
                continue
            if not (isinstance(a, slice) and isinstance(b, slice)):
                return None
            if a.step not in (None, 1) or b.step not in (None, 1):
                return None
            span = range(*b.indices(out.shape[i]))
            if not span or len(range(*a.indices(spec.shape[i]))) != len(span):
                raise UnsupportedVIndexingError("incompatible slice dimensions")
            rect.append((span.start, span.stop))
        for parts in (src, dst):
            v = parts[axis]
            if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind in "iu":
                parts[axis] = np.require(v, dtype=np.int64, requirements=["C", "A"])
            elif not isinstance(v, slice):
                return None
        if (
            isinstance(out, np.ma.MaskedArray)
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or out.dtype != spec.dtype.to_native_dtype().newbyteorder("=")
        ):
            raise UnsupportedVIndexingError(
                "indexed reads require a matching writable NumPy output"
            )
        runs = ChunkItem.paired_runs(
            src[axis], dst[axis], spec.shape[axis], out.shape[axis]
        )
        if runs is None:
            raise DiscontiguousArrayError(
                "cannot represent this selection compactly as slices"
            )
        intervals = outputs.setdefault(tuple(rect), [])
        for start, position, length in runs:
            intervals.append((position, position + length))
            src[axis] = slice(start, start + length)
            dst[axis] = slice(position, position + length)
            items.append(ChunkItem(getter.path, src, spec.shape, dst, out.shape))
    _check_outputs(outputs)
    return items
