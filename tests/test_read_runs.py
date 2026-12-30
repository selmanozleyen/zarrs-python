from __future__ import annotations

import numpy as np
import pytest
import zarr

from zarrs._internal import ChunkItem
from zarrs._runs import _check_outputs
from zarrs.utils import (
    DiscontiguousArrayError,
    UnsupportedVIndexingError,
)


def test_paired_runs():
    # Two runs on each side, with different boundaries.
    src = np.r_[0:3, 10:15]
    dst = np.r_[0:4, 8:12]
    assert ChunkItem.paired_runs(src, dst, 15, 12) == [
        (0, 0, 3),
        (10, 3, 1),
        (11, 8, 4),
    ]
    assert ChunkItem.paired_runs(np.arange(8), dst, 8, 12) == [(0, 0, 4), (4, 8, 4)]
    assert ChunkItem.paired_runs(src, slice(2, 10), 15, 12) == [(0, 2, 3), (10, 5, 5)]
    for invalid in [dst[:-1], np.r_[0:4, 3:7], dst[::-1].copy(), dst + 1]:
        assert ChunkItem.paired_runs(src, invalid, 15, 12) is None
    assert ChunkItem.paired_runs(src, dst, 14, 12) is None
    assert ChunkItem.paired_runs(src - 1, dst, 15, 12) is None


def test_compact_runs_only():
    # Two triples need six integers. Require a strict saving over the vector.
    assert ChunkItem.paired_runs(np.r_[0:3, 5:8], slice(None), 8, 6) is None
    assert ChunkItem.paired_runs(np.r_[0:3, 5:9], slice(None), 9, 7) == [
        (0, 0, 3),
        (5, 3, 4),
    ]


def test_different_chunks_cannot_write_the_same_output():
    with pytest.raises(UnsupportedVIndexingError, match="overlap"):
        _check_outputs({(): [(2, 4), (0, 3)]})
    with pytest.raises(UnsupportedVIndexingError, match="overlap"):
        _check_outputs({((0, 4),): [(0, 2)], ((3, 5),): [(0, 2)]})


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_read_runs(tmp_path, axis, sharded, compressed):
    data = np.arange(64 * 64, dtype=np.int32).reshape(64, 64)
    a = zarr.create_array(
        str(tmp_path / "a"),
        data=data,
        chunks=(8, 8) if sharded else (32, 32),
        shards=(32, 32) if sharded else None,
        compressors=[zarr.codecs.ZstdCodec()] if compressed else None,
    )
    # Older Zarr versions may expand the other slice to an integer axis or
    # permute equal chunk IDs. Those cases should still work via fallback.
    for indices in (
        np.r_[0:8, 32:40, 8:16, 40:48],
        np.r_[0:3, 10, 32:36, 11:15],
        np.r_[4:16, 4:16],
        np.r_[2:9, 17:26],
    ):
        selection = [slice(1, 62)] * 2
        selection[axis] = indices
        np.testing.assert_array_equal(
            a.oindex[tuple(selection)], data[tuple(selection)]
        )


def test_fallback(tmp_path):
    data = np.arange(64 * 64, dtype=np.int32).reshape(64, 64)
    a = zarr.create_array(str(tmp_path / "a"), data=data, chunks=(32, 32))
    for idx in (np.arange(31, -1, -1), np.array([3, 3, 3]), np.r_[0:8, 32:47:2]):
        np.testing.assert_array_equal(a.oindex[idx, :], data[idx, :])


def test_output_buffer(tmp_path):
    from zarr.core.buffer.cpu import NDBuffer

    data = np.arange(64, dtype=np.int32)
    rows = np.r_[0:8, 20:28, 32:40, 52:60]
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(str(tmp_path / "a"), data=data, chunks=(32,))
        dest = np.memmap(
            tmp_path / "dest", dtype=data.dtype, mode="w+", shape=rows.shape
        )
        a.get_orthogonal_selection((rows,), out=NDBuffer.from_numpy_array(dest))
        np.testing.assert_array_equal(dest, data[rows])
        with pytest.raises(DiscontiguousArrayError):
            a.oindex[np.arange(0, 32, 2)]
