"""kerchunk-style references (fsspec's ReferenceFileSystem) read through zarrs."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import fsspec
import numcodecs
import numpy as np
import pytest
import zarr
from zarr.storage import FsspecStore

if TYPE_CHECKING:
    from pathlib import Path

METADATA = ("zarr.json", ".zarray", ".zattrs", ".zgroup")


def blob_references(root: Path, blob: Path) -> dict:
    """Metadata inline, every chunk as ``[blob, offset, length]`` into one file."""
    refs = {}
    with blob.open("wb") as out:
        out.write(b"header")  # so no chunk starts at offset 0
        for dirpath, _, files in os.walk(root):
            for f in sorted(files):
                p = os.path.join(dirpath, f)
                key = os.path.relpath(p, root)
                data = open(p, "rb").read()  # noqa: PTH123, SIM115
                if f in METADATA:
                    refs[key] = data.decode()
                else:
                    refs[key] = [str(blob), out.tell(), len(data)]
                    out.write(data)
                    out.write(b"gap")  # bytes that must not leak into the chunk
    return {"version": 1, "refs": refs}


def reference_store(refs: dict, **kwargs) -> FsspecStore:
    fs = fsspec.filesystem("reference", fo=refs, asynchronous=True, **kwargs)
    return FsspecStore(fs, path="", read_only=True)


CASES = {
    "v3_sharded": {"zarr_format": 3, "chunks": (8, 16), "shards": (32, 16)},
    "v3_plain": {"zarr_format": 3, "chunks": (8, 16)},
    "v2_zlib": {
        "zarr_format": 2,
        "chunks": (8, 16),
        "compressors": numcodecs.Zlib(level=1),
    },
}


@pytest.mark.parametrize("case", CASES)
def test_references_read_through_zarrs(tmp_path: Path, case: str) -> None:
    data = np.arange(64 * 16, dtype="f4").reshape(64, 16)
    a = zarr.create_array(
        tmp_path / case, shape=data.shape, dtype="f4", **CASES[case]
    )
    a[:] = data
    refs = blob_references(tmp_path / case, tmp_path / "blob.bin")

    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(reference_store(refs, remote_protocol="file"), mode="r")
        assert arr._async_array.codec_pipeline.impl is not None
        np.testing.assert_array_equal(arr[:], data)
        np.testing.assert_array_equal(arr[[1, 9, 40], 2:5], data[[1, 9, 40], 2:5])
        np.testing.assert_array_equal(arr[33:35, 15], data[33:35, 15])


def test_references_missing_chunk_is_fill_value(tmp_path: Path) -> None:
    a = zarr.create_array(
        tmp_path / "a", shape=(16,), chunks=(8,), dtype="i4", fill_value=-1
    )
    a[:8] = np.arange(8)
    refs = blob_references(tmp_path / "a", tmp_path / "blob.bin")
    with zarr.config.set({"codec_pipeline.strict": True}):
        arr = zarr.open_array(reference_store(refs), mode="r")
        np.testing.assert_array_equal(arr[:], [*range(8), *[-1] * 8])


def test_references_to_remote_files_warn(tmp_path: Path) -> None:
    a = zarr.create_array(tmp_path / "a", shape=(8,), chunks=(8,), dtype="i4")
    refs = blob_references(tmp_path / "a", tmp_path / "blob.bin")
    refs["refs"]["c/0"] = ["memory://blob.bin", 0, 32]
    with pytest.warns(UserWarning, match=r"ReferenceFileSystem.*references to"):
        zarr.open_array(reference_store(refs), mode="r")
