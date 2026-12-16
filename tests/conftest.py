from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pytest
import zarr
from zarr import config
from zarr.storage import FsspecStore, LocalStore, MemoryStore, ZipStore

import zarrs._internal
from zarrs._internal import CodecPipelineImpl

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path
    from typing import Literal

    from zarr.abc.store import Store
    from zarr.core.common import MemoryOrder


def stats(name: str) -> Any:
    """`zarrs._internal.<name>`, a counter read-back that the `stats` build feature compiles in,
    or skip the test: a build without the feature keeps no counters."""
    read_back = getattr(zarrs._internal, name, None)
    if read_back is None:
        pytest.skip(f"zarrs was built without the `stats` feature, so it has no {name}")
    return read_back


@dataclass
class ArrayRequest:
    shape: tuple[int, ...]
    dtype: str
    order: MemoryOrder


@pytest.fixture
def entries(monkeypatch) -> dict[str, int]:
    """How many batches reached the Rust read path, rather than falling back to zarr-python."""
    counts = {"rust_reads": 0}
    original = CodecPipelineImpl.retrieve_chunk_items_and_apply_index

    def wrapper(self, *args, **kwargs):
        counts["rust_reads"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        CodecPipelineImpl, "retrieve_chunk_items_and_apply_index", wrapper
    )
    return counts


def open_strict(path: Path, mode: str = "r+") -> zarr.Array:
    """Open with no fallback, so a selection the Rust path declines raises.

    `strict` is read at open, when the pipeline is built, so it is set around the open.
    """
    with config.set({
        "codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
        "codec_pipeline.strict": True,
    }):
        return zarr.open_array(path, mode=mode)


@pytest.fixture(autouse=True)
def _setup_codec_pipeline():
    config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
    pass


async def parse_store(
    store: Literal["local", "memory", "remote", "zip"], path: Path
) -> LocalStore | MemoryStore | FsspecStore | ZipStore:
    if store == "local":
        return await LocalStore.open(path)
    if store == "memory":
        return await MemoryStore.open()
    if store == "remote":
        return await FsspecStore.open(url=path)
    if store == "zip":
        return await ZipStore.open(path / "zarr.zip")
    raise AssertionError


@pytest.fixture(params=["local"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    param = request.param
    return await parse_store(param, tmp_path)


@pytest.fixture
def array_fixture(request: pytest.FixtureRequest) -> npt.NDArray[Any]:
    array_request: ArrayRequest = request.param
    return (
        np
        .arange(np.prod(array_request.shape))
        .reshape(array_request.shape, order=array_request.order)
        .astype(array_request.dtype)
    )


# tests that also fail with zarr-python's default codec pipeline
zarr_python_default_codec_pipeline_failures = [
    # ellipsis weirdness, need to report, v3
    "test_roundtrip[oindex-2d-contiguous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip[oindex-2d-discontinuous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-contiguous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-discontinuous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip[oindex-2d-across_chunks_indices_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-ellipsis-across_chunks_indices_array-v3]",
    "test_roundtrip[vindex-2d-across_chunks_indices_array-ellipsis-v3]",
    "test_roundtrip[vindex-2d-ellipsis-contiguous_in_chunk_array-v3]",
    "test_roundtrip[vindex-2d-ellipsis-discontinuous_in_chunk_array-v3]",
    "test_roundtrip_read_only_zarrs[oindex-2d-contiguous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[oindex-2d-discontinuous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-contiguous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-discontinuous_in_chunk_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[oindex-2d-across_chunks_indices_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-across_chunks_indices_array-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-across_chunks_indices_array-ellipsis-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-contiguous_in_chunk_array-v3]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-discontinuous_in_chunk_array-v3]",
    # v2
    "test_roundtrip[oindex-2d-contiguous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip[oindex-2d-discontinuous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-contiguous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-discontinuous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip[oindex-2d-across_chunks_indices_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-ellipsis-across_chunks_indices_array-v2]",
    "test_roundtrip[vindex-2d-across_chunks_indices_array-ellipsis-v2]",
    "test_roundtrip[vindex-2d-ellipsis-contiguous_in_chunk_array-v2]",
    "test_roundtrip[vindex-2d-ellipsis-discontinuous_in_chunk_array-v2]",
    "test_roundtrip_read_only_zarrs[oindex-2d-contiguous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[oindex-2d-discontinuous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-contiguous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-discontinuous_in_chunk_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[oindex-2d-across_chunks_indices_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-across_chunks_indices_array-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-across_chunks_indices_array-ellipsis-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-contiguous_in_chunk_array-v2]",
    "test_roundtrip_read_only_zarrs[vindex-2d-ellipsis-discontinuous_in_chunk_array-v2]",
    # need to investigate this one - it seems to fail with the default pipeline
    # but it makes some sense that it succeeds with ours since we fall-back to numpy indexing
    # in the case of a collapsed dimension
    # "test_roundtrip_read_only_zarrs[vindex-2d-contiguous_in_chunk_array-contiguous_in_chunk_array]",
]


def pytest_collection_modifyitems(
    config: pytest.Config, items: Iterable[pytest.Item]
) -> None:
    for item in items:
        if item.name in zarr_python_default_codec_pipeline_failures:
            xfail_marker = pytest.mark.xfail(
                reason="This test fails with the zarr-python default codec pipeline."
            )
            item.add_marker(xfail_marker)
        if "gpu" in item.keywords and find_spec("cupy") is None:
            item.add_marker(pytest.mark.skip(reason="CuPy is not installed"))
