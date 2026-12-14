"""kerchunk-style references (fsspec's ReferenceFileSystem) read through zarrs."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import fsspec
import numcodecs
import numpy as np
import pytest
import zarr
from zarr.storage import FsspecStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

METADATA = ("zarr.json", ".zarray", ".zattrs", ".zgroup")
STRICT = {"codec_pipeline.strict": True}
DATA = np.arange(64 * 16, dtype="f4").reshape(64, 16)


def blob_references(
    root: Path,
    blob: Path,
    *,
    prefix: str = "",
    url: Callable[[Path], str | None] = str,
) -> dict:
    """Metadata inline, every chunk as ``[url, offset, length]`` into one file."""
    refs = {}
    with blob.open("wb") as out:
        out.write(b"header")  # so no chunk starts at offset 0
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            key = prefix + p.relative_to(root).as_posix()
            if p.name in METADATA:
                refs[key] = p.read_text()
            else:
                data = p.read_bytes()
                refs[key] = [url(blob), out.tell(), len(data)]
                out.write(data + b"gap")  # bytes that must not leak into the chunk
    return {"version": 1, "refs": refs}


def reference_store(
    refs: dict, path: str = "", *, read_only: bool = True, **kwargs
) -> FsspecStore:
    fs = fsspec.filesystem("reference", fo=refs, asynchronous=True, **kwargs)
    return FsspecStore(fs, path=path, read_only=read_only)


def write_array(root: Path, **kwargs) -> Path:
    zarr.create_array(root, shape=DATA.shape, dtype="f4", chunks=(8, 16), **kwargs)[
        :
    ] = DATA
    return root


def assert_read_by_zarrs(store: FsspecStore, **kwargs) -> None:
    with zarr.config.set(STRICT):
        arr = zarr.open_array(store, mode="r", **kwargs)
        np.testing.assert_array_equal(arr[:], DATA)
        np.testing.assert_array_equal(arr[[1, 9, 40], 2:5], DATA[[1, 9, 40], 2:5])
        np.testing.assert_array_equal(arr[33:35, 15], DATA[33:35, 15])


def assert_falls_back(store: FsspecStore, match: str, **kwargs) -> zarr.Array:
    with pytest.warns(UserWarning, match=match):
        return zarr.open_array(store, mode="r", **kwargs)


CASES = {
    "v3_sharded": {"zarr_format": 3, "shards": (32, 16)},
    "v3_plain": {"zarr_format": 3},
    "v2_zlib": {"zarr_format": 2, "compressors": numcodecs.Zlib(level=1)},
}


@pytest.mark.parametrize("case", CASES)
def test_references_read_through_zarrs(tmp_path: Path, case: str) -> None:
    root = write_array(tmp_path / case, **CASES[case])
    refs = blob_references(root, tmp_path / "blob.bin")
    assert_read_by_zarrs(reference_store(refs, remote_protocol="file"))


@pytest.mark.parametrize("direct_io", [False, True])
def test_references_direct_io(tmp_path: Path, *, direct_io: bool) -> None:
    root = write_array(tmp_path / "a", shards=(32, 16))
    refs = blob_references(root, tmp_path / "blob.bin")
    with zarr.config.set(
        {
            "codec_pipeline.direct_io": direct_io,
            "codec_pipeline.file_handle_cache_size": 8,
        }
    ):
        assert_read_by_zarrs(reference_store(refs))


@pytest.mark.parametrize(
    ("store_path", "prefix"),
    [
        ("x", "x/"),
        ("x/", "x/"),
        ("/x", "/x/"),
        ("g/x", "g/x/"),
        ("reference://x", "x/"),
    ],
)
def test_references_store_path(tmp_path: Path, store_path: str, prefix: str) -> None:
    root = write_array(tmp_path / "a")
    refs = blob_references(root, tmp_path / "blob.bin", prefix=prefix)
    # outside the store path, so never resolved: fsspec has no memory filesystem here
    refs["refs"]["other/c/0/0"] = ["memory://other.bin", 0, 1]
    assert_read_by_zarrs(reference_store(refs, store_path))


def test_references_array_in_a_group(tmp_path: Path) -> None:
    group = zarr.create_group(tmp_path / "g")
    group.create_array("a", shape=DATA.shape, dtype="f4", chunks=(8, 16))[:] = DATA
    refs = blob_references(tmp_path / "g", tmp_path / "blob.bin")
    assert_read_by_zarrs(reference_store(refs), path="a")


@pytest.mark.parametrize("form", ["file_url", "relative", "target"])
def test_references_url_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    root = write_array(tmp_path / "a")
    blob = tmp_path / "blob.bin"
    kwargs = {}
    if form == "file_url":
        url = lambda p: p.as_uri()  # noqa: E731
    elif form == "relative":
        monkeypatch.chdir(tmp_path)
        url = lambda p: p.name  # noqa: E731
    else:  # a null url means the filesystem's target
        url = lambda _: None  # noqa: E731
        kwargs = {"target": str(blob)}
    refs = blob_references(root, blob, url=url)
    assert_read_by_zarrs(reference_store(refs, **kwargs))


def test_references_whole_files_and_inline_chunks(tmp_path: Path) -> None:
    root = write_array(tmp_path / "a")
    refs = {}
    chunks = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        key = p.relative_to(root).as_posix()
        if p.name in METADATA:
            refs[key] = p.read_text()
            continue
        chunks += 1
        if chunks % 2:
            refs[key] = [str(p)]  # the whole file
        else:
            refs[key] = "base64:" + base64.b64encode(p.read_bytes()).decode()
    refs = {"version": 1, "refs": refs}
    assert_read_by_zarrs(reference_store(refs))


def test_references_missing_chunk_is_fill_value(tmp_path: Path) -> None:
    a = zarr.create_array(
        tmp_path / "a", shape=(16,), chunks=(8,), dtype="i4", fill_value=-1
    )
    a[:8] = np.arange(8)
    refs = blob_references(tmp_path / "a", tmp_path / "blob.bin")
    with zarr.config.set(STRICT):
        arr = zarr.open_array(reference_store(refs), mode="r")
        np.testing.assert_array_equal(arr[:], [*range(8), *[-1] * 8])


def test_references_missing_target_is_an_error(tmp_path: Path) -> None:
    """A reference to a missing file must not read as the fill value."""
    root = write_array(tmp_path / "a")
    refs = blob_references(root, tmp_path / "blob.bin")
    refs["refs"]["c/0/0"] = [str(tmp_path / "nope.bin"), 6, 40]
    with zarr.config.set(STRICT):
        arr = zarr.open_array(reference_store(refs), mode="r")
        with pytest.raises(Exception, match="nope.bin"):
            arr[:8]


@pytest.mark.parametrize("position", ["first", "last"])
def test_references_to_remote_files_warn(tmp_path: Path, position: str) -> None:
    """Opening warns, never raises, wherever the remote reference is."""
    root = write_array(tmp_path / "a")
    refs = blob_references(root, tmp_path / "blob.bin")
    remote = ["memory://blob.bin", 0, 32]
    local = {k: v for k, v in refs["refs"].items() if k != "c/0/0"}
    refs["refs"] = (
        {"c/0/0": remote} | local if position == "first" else local | {"c/0/0": remote}
    )
    assert_falls_back(reference_store(refs), r"ReferenceFileSystem.*references to")


def test_references_through_filecache_warn(tmp_path: Path) -> None:
    """filecache is not a local filesystem, though its protocol contains "file"."""
    root = write_array(tmp_path / "a")
    blob = tmp_path / "blob.bin"
    refs = blob_references(root, blob, url=lambda p: "/" + p.name)
    store = reference_store(
        refs,
        remote_protocol="filecache",
        remote_options={
            "target_protocol": "memory",
            "cache_storage": str(tmp_path / "cache"),
        },
    )
    assert_falls_back(store, r"ReferenceFileSystem.*references to")


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda blob: [str(blob), 0], id="two-element"),
        pytest.param(lambda blob: [str(blob), 10, -5], id="negative-size"),
        pytest.param(lambda blob: [str(blob), -1, 5], id="negative-offset"),
    ],
)
def test_malformed_references_warn(tmp_path: Path, bad: Callable[[Path], list]) -> None:
    root = write_array(tmp_path / "a")
    blob = tmp_path / "blob.bin"
    refs = blob_references(root, blob)
    refs["refs"]["c/7/0"] = bad(blob)
    assert_falls_back(
        reference_store(refs), r"ReferenceFileSystem.*cannot resolve|negative size"
    )


def test_other_allowed_exceptions_fall_back(tmp_path: Path) -> None:
    """With no allowed exceptions fsspec raises for a missing chunk, where zarrs reads fill."""
    root = write_array(tmp_path / "a")
    refs = blob_references(root, tmp_path / "blob.bin")
    fs = fsspec.filesystem("reference", fo=refs, asynchronous=True)
    store = FsspecStore(fs, read_only=True, allowed_exceptions=())
    with pytest.warns(UserWarning, match="does not support ReferenceFileSystem"):
        zarr.open_array(store, mode="r", zarr_format=3)


def test_writable_reference_store_falls_back() -> None:
    """Writes land in fsspec's in-memory references, which zarrs would not see."""
    store = reference_store({"version": 1, "refs": {}}, read_only=False)
    with pytest.warns(UserWarning, match="does not support ReferenceFileSystem"):
        arr = zarr.create_array(store, shape=(4,), chunks=(2,), dtype="i4")
    arr[:] = np.arange(4)
    np.testing.assert_array_equal(arr[:], np.arange(4))


def test_parquet_references_fall_back(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("fastparquet")
    from fsspec.implementations.reference import LazyReferenceMapper

    # LazyReferenceMapper holds v2 arrays, one parquet directory per array
    root = write_array(tmp_path / "a", zarr_format=2)
    refs = blob_references(root, tmp_path / "blob.bin", prefix="a/")["refs"]
    refs[".zgroup"] = '{"zarr_format": 2}'
    lazy = LazyReferenceMapper.create(str(tmp_path / "refs.parq"), record_size=4)
    for k, v in refs.items():
        lazy[k] = v.encode() if isinstance(v, str) else v
    lazy.flush()
    store = reference_store(str(tmp_path / "refs.parq"), "a")
    # zarr_format=2: fsspec's lazy mapper cannot parse the zarr.json zarr probes for first
    arr = assert_falls_back(
        store, r"ReferenceFileSystem.*lazy \(parquet\)", zarr_format=2
    )
    np.testing.assert_array_equal(arr[:], DATA)


def count_reads(fs) -> list[str]:
    """Record the chunk references fsspec decodes: zarr reads metadata through it too."""
    calls, cat = [], fs._cat_common

    def counted(path, *args, **kwargs):
        if path.rsplit("/", 1)[-1] not in METADATA:
            calls.append(path)
        return cat(path, *args, **kwargs)

    fs._cat_common = counted
    return calls


def test_references_are_read_once_per_filesystem(tmp_path: Path) -> None:
    group = zarr.create_group(tmp_path / "g")
    for name in ("a", "b"):
        group.create_array(name, shape=DATA.shape, dtype="f4", chunks=(8, 16))[:] = DATA
    refs = blob_references(tmp_path / "g", tmp_path / "blob.bin")
    store = reference_store(refs)
    calls = count_reads(store.fs)
    assert_read_by_zarrs(store, path="a")
    assert calls
    calls.clear()
    assert_read_by_zarrs(store, path="b")
    assert_read_by_zarrs(FsspecStore(store.fs, read_only=True), path="a")
    assert not calls


def test_changed_references_are_read_again(tmp_path: Path) -> None:
    a = zarr.create_array(
        tmp_path / "a", shape=(16,), chunks=(8,), dtype="i4", fill_value=-1
    )
    a[:] = np.arange(16)
    refs = blob_references(tmp_path / "a", tmp_path / "blob.bin")
    c1 = refs["refs"].pop("c/1")
    store = reference_store(refs)
    with zarr.config.set(STRICT):
        arr = zarr.open_array(store, mode="r")
        np.testing.assert_array_equal(arr[:], [*range(8), *[-1] * 8])
        store.fs.references["c/1"] = c1
        arr = zarr.open_array(store, mode="r")
        np.testing.assert_array_equal(arr[:], np.arange(16))


def test_declined_references_are_not_read_again(tmp_path: Path) -> None:
    root = write_array(tmp_path / "a")
    refs = blob_references(root, tmp_path / "blob.bin")
    refs["refs"]["c/0/0"] = ["memory://blob.bin", 0, 32]
    store = reference_store(refs)
    calls = count_reads(store.fs)
    assert_falls_back(store, r"ReferenceFileSystem.*references to")
    assert calls
    calls.clear()
    assert_falls_back(store, r"ReferenceFileSystem.*references to")
    assert not calls


def test_unpickled_arrays_share_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unpickled filesystem holds a copy of the references, equal to the original."""
    import pickle

    from fsspec.implementations.reference import ReferenceFileSystem

    root = write_array(tmp_path / "a")
    store = reference_store(blob_references(root, tmp_path / "blob.bin"))
    with zarr.config.set(STRICT):
        arr = zarr.open_array(store, mode="r")
        calls, cat = [], ReferenceFileSystem._cat_common

        def counted(self, path, *args, **kwargs):
            if path.rsplit("/", 1)[-1] not in METADATA:
                calls.append(path)
            return cat(self, path, *args, **kwargs)

        monkeypatch.setattr(ReferenceFileSystem, "_cat_common", counted)
        copy = pickle.loads(pickle.dumps(arr))
        assert copy.store.fs is not store.fs
        np.testing.assert_array_equal(copy[:], DATA)
    assert not calls


def test_rewritten_reference_file_is_read_again(tmp_path: Path) -> None:
    """A path `fo` keeps its fsspec token when the file changes; the references do not."""
    import json

    root = write_array(tmp_path / "a")
    path = tmp_path / "refs.json"
    path.write_text(json.dumps(blob_references(root, tmp_path / "blob.bin")))
    with zarr.config.set(STRICT):
        zarr.open_array(reference_store(str(path)), mode="r")[:]
        zarr.open_array(root, mode="r+")[:] = -DATA
        path.write_text(json.dumps(blob_references(root, tmp_path / "blob2.bin")))
        arr = zarr.open_array(reference_store(str(path)), mode="r")
        np.testing.assert_array_equal(arr[:], -DATA)
