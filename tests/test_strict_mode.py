"""Tests for strict mode configuration.

This module tests the codec_pipeline.strict configuration option that controls
whether ZarrsCodecPipeline raises exceptions or falls back to BatchedCodecPipeline
for unsupported operations.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
from zarr.codecs import ShardingCodec, TransposeCodec, ZstdCodec
from zarr.storage import MemoryStore, StorePath

from zarrs.pipeline import (
    DiscontiguousArrayError,
    UnsupportedDataTypeError,
    UnsupportedMetadataError,
)

if TYPE_CHECKING:
    from zarr.abc.store import Store


@pytest.mark.parametrize("codec_pipeline_strict", [False, True])
class TestStrictMode:
    """Tests that verify behavior with strict mode enabled (exceptions) and disabled (fallback)."""

    @pytest.fixture(autouse=True)
    def setup(self, *, codec_pipeline_strict: bool):
        """Configure strict mode for these tests."""
        zarr.config.set({"codec_pipeline.strict": codec_pipeline_strict})
        yield
        # Reset to default after test
        zarr.config.set({"codec_pipeline.strict": False})

    def test_unsupported_store(self, *, codec_pipeline_strict: bool) -> None:
        """A store zarrs-python cannot open warns and falls back, or raises under strict.

        It used to fall back silently: the store error was a NotImplementedError, which
        zarr's create_codec_pipeline swallows before strict mode sees it.
        """
        store = MemoryStore()
        if codec_pipeline_strict:
            with pytest.raises(UnsupportedMetadataError):
                zarr.create_array(store, shape=(4,), dtype="i4")
            return
        with pytest.warns(UserWarning, match=r"does not support MemoryStore stores"):
            arr = zarr.create_array(store, shape=(4,), dtype="i4")
        arr[:] = np.arange(4)
        np.testing.assert_array_equal(arr[:], np.arange(4))

    @pytest.mark.filterwarnings(
        "ignore:Array is unsupported by ZarrsCodecPipeline:UserWarning"
    )
    @pytest.mark.parametrize("store", ["local"], indirect=["store"])
    def test_unsupported_dtype(
        self, store: Store, *, codec_pipeline_strict: bool
    ) -> None:
        """Test that unsupported dtypes raise or fall back based on strict mode.

        Variable-length data types are supported by zarrs, but not zarrs-python.
        zarrs-python errors out on read/write rather than array creation.
        """
        data = np.array(["hello", "world"], dtype=object)

        sp = StorePath(store, path="vlen_test")
        arr = zarr.create_array(
            sp,
            shape=data.shape,
            chunks=data.shape,
            dtype=str,
            fill_value="",
        )

        with (
            pytest.raises(UnsupportedDataTypeError)
            if codec_pipeline_strict
            else nullcontext()
        ):
            arr[:] = data
        if not codec_pipeline_strict:
            result = arr[:]
            assert np.array_equal(result, data)

    @pytest.mark.parametrize("store", ["local"], indirect=["store"])
    def test_advanced_indexing(
        self, store: Store, *, codec_pipeline_strict: bool
    ) -> None:
        """Test that advanced indexing raises or falls back based on strict mode.

        Strided and fancy indexing are unsupported by zarrs-python.
        """
        sp = StorePath(store, path="ellipsis_test")
        arr = zarr.create_array(
            sp,
            shape=(10, 10),
            chunks=(5, 5),
            dtype=np.float64,
            fill_value=0.0,
        )

        data = np.arange(100).reshape(10, 10)
        arr[:] = data

        with (
            pytest.raises(DiscontiguousArrayError)
            if codec_pipeline_strict
            else nullcontext()
        ):
            arr[:, ::2] = data[:, ::2]
            arr[[0, 2], [0, 1]] = data[[0, 2], [0, 1]]

    @pytest.mark.parametrize("store", ["local"], indirect=["store"])
    def test_supported_operations_still_work(
        self, store: Store, *, codec_pipeline_strict: bool
    ) -> None:
        """Test that supported operations work in both strict and non-strict modes."""
        sp = StorePath(store, path="normal_test")
        arr = zarr.create_array(
            sp,
            shape=(10, 10),
            chunks=(5, 5),
            dtype=np.float64,
            fill_value=0.0,
        )

        data = np.arange(100).reshape(10, 10).astype(np.float64)

        arr[:] = data
        assert np.array_equal(arr[:], data)

        # Contiguous slicing should work
        assert np.array_equal(arr[0:5, 0:5], data[0:5, 0:5])

        # Integer indexing should work
        assert arr[5, 5] == data[5, 5]
        # Dropping a leading axis across multiple chunks (#208)
        assert np.array_equal(arr[5], data[5])

        # Contiguous array indexing should work
        indices = np.array([1, 2, 3])
        assert np.array_equal(arr[indices, 0], data[indices, 0])


@pytest.mark.filterwarnings("ignore:Combining a `sharding_indexed` codec")
@pytest.mark.parametrize(
    "codecs",
    [
        [TransposeCodec(order=(1, 0)), ShardingCodec(chunk_shape=(4, 4))],
        [ShardingCodec(chunk_shape=(4, 4)), ZstdCodec()],
    ],
    ids=["transpose-sharding", "sharding-zstd"],
)
def test_a_codec_beside_sharding_is_read_in_rust(tmp_path, codecs):
    """The whole shard is the unit then; strict mode must not refuse it."""
    data = np.arange(32 * 32, dtype="f8").reshape(32, 32)
    arr = zarr.create(
        store=tmp_path, shape=data.shape, chunks=(16, 16), dtype="f8", codecs=codecs
    )
    arr[:] = data
    with zarr.config.set({"codec_pipeline.strict": True}):
        strict = zarr.open_array(tmp_path, mode="r")
        assert np.array_equal(strict[3:29, 5:27], data[3:29, 5:27])
