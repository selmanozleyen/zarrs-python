from __future__ import annotations

import asyncio
import json
import mmap
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, TypedDict
from warnings import warn

import numpy as np
from zarr.abc.codec import Codec, CodecPipeline
from zarr.codecs import ShardingCodec, TransposeCodec
from zarr.codecs._v2 import V2Codec
from zarr.core import BatchedCodecPipeline
from zarr.core.config import config
from zarr.core.metadata import ArrayMetadata, ArrayV2Metadata, ArrayV3Metadata

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import Self

    from zarr.abc.store import ByteGetter, ByteSetter, Store
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, NDArrayLike, NDBuffer
    from zarr.core.chunk_grids import ChunkGrid
    from zarr.core.indexing import SelectorTuple
    from zarr.dtype import ZDType

from ._internal import CodecPipelineImpl
from .utils import (
    DiscontiguousArrayError,
    FillValueNoneError,
    UnsupportedVIndexingError,
    make_chunk_info_for_rust_with_indices,
)


class UnsupportedDataTypeError(Exception):
    pass


class UnsupportedMetadataError(Exception):
    pass


class UnsupportedBufferError(Exception):
    """The buffer is incompatible with the Rust pipeline."""


def _raise_error_on_non_host_buffer(buf: NDBuffer) -> None:
    if not isinstance(buf.as_ndarray_like(), np.ndarray):
        raise UnsupportedBufferError()


def get_codec_pipeline_impl(
    metadata: ArrayMetadata, store: Store, *, strict: bool
) -> CodecPipelineImpl | None:
    try:
        array_metadata_json = json.dumps(metadata.to_dict())
        # Maintain old behavior: https://github.com/zarrs/zarrs-python/tree/b36ba797cafec77f5f41a25316be02c718a2b4f8?tab=readme-ov-file#configuration
        validate_checksums = config.get("codec_pipeline.validate_checksums", True)
        if validate_checksums is None:
            validate_checksums = True
        return CodecPipelineImpl(
            array_metadata_json,
            store_config=store,
            validate_checksums=validate_checksums,
            chunk_concurrent_minimum=config.get(
                "codec_pipeline.chunk_concurrent_minimum", None
            ),
            chunk_concurrent_maximum=config.get(
                "codec_pipeline.chunk_concurrent_maximum", None
            ),
            num_threads=config.get("threading.max_workers", None),
            uncompressed_split_min_avg_gap_bytes=config.get(
                "codec_pipeline.uncompressed_split_min_avg_gap_bytes", 64 * 1024
            ),
            local_uncompressed_partial_max_gap_bytes=config.get(
                "codec_pipeline.local_uncompressed_partial_max_gap_bytes", mmap.PAGESIZE
            ),
            local_max_coalesced_bytes=config.get(
                "codec_pipeline.local_max_coalesced_bytes", 1 << 20
            ),
            shard_index_cache_size=config.get(
                "codec_pipeline.shard_index_cache_size", 0
            ),
            read_workers=config.get("codec_pipeline.read_workers", None),
            decode_workers=config.get("codec_pipeline.decode_workers", None),
            read_ahead_bytes=config.get("codec_pipeline.read_ahead_bytes", 512 << 20),
            kept_decode_buffer_bytes=config.get(
                "codec_pipeline.kept_decode_buffer_bytes", 512 << 20
            ),
            direct_io=config.get("codec_pipeline.direct_io", False),
            file_handle_cache_size=config.get(
                "codec_pipeline.file_handle_cache_size", 0
            ),
        )
    except TypeError as e:
        if strict:
            raise UnsupportedMetadataError() from e

        warn(
            f"Array is unsupported by ZarrsCodecPipeline: {e}",
            category=UserWarning,
        )
        return None


def get_codec_pipeline_fallback(
    metadata: ArrayMetadata, *, strict: bool
) -> BatchedCodecPipeline | None:
    if strict:
        return None
    else:
        codecs = array_metadata_to_codecs(metadata)
        return BatchedCodecPipeline.from_codecs(codecs)


class ZarrsCodecPipelineState(TypedDict):
    codec_metadata_json: str
    codecs: tuple[Codec, ...]


def array_metadata_to_codecs(metadata: ArrayMetadata) -> list[Codec]:
    if isinstance(metadata, ArrayV3Metadata):
        return metadata.codecs
    elif isinstance(metadata, ArrayV2Metadata):
        v2_codec = V2Codec(filters=metadata.filters, compressor=metadata.compressor)
        return [v2_codec]


@dataclass
class ZarrsCodecPipeline(CodecPipeline):
    metadata: ArrayMetadata
    store: Store
    impl: CodecPipelineImpl | None
    python_impl: BatchedCodecPipeline | None

    def __getstate__(self) -> ZarrsCodecPipelineState:
        return {"metadata": self.metadata, "store": self.store}

    def __setstate__(self, state: ZarrsCodecPipelineState):
        self.metadata = state["metadata"]
        self.store = state["store"]
        strict = config.get("codec_pipeline.strict", False)
        self.impl = get_codec_pipeline_impl(self.metadata, self.store, strict=strict)
        self.python_impl = get_codec_pipeline_fallback(self.metadata, strict=strict)

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Self:
        return self

    @classmethod
    def from_codecs(cls, codecs: Iterable[Codec]) -> Self:
        return BatchedCodecPipeline.from_codecs(codecs)

    @classmethod
    def from_array_metadata_and_store(
        cls, array_metadata: ArrayMetadata, store: Store
    ) -> Self:
        strict = config.get("codec_pipeline.strict", False)
        return cls(
            metadata=array_metadata,
            store=store,
            impl=get_codec_pipeline_impl(array_metadata, store, strict=strict),
            python_impl=get_codec_pipeline_fallback(array_metadata, strict=strict),
        )

    @property
    def supports_partial_decode(self) -> bool:
        return False

    @property
    def supports_partial_encode(self) -> bool:
        return False

    def __iter__(self) -> Iterator[Codec]:
        yield from self.codecs

    def validate(
        self, *, shape: tuple[int, ...], dtype: ZDType, chunk_grid: ChunkGrid
    ) -> None:
        raise NotImplementedError("validate")

    def compute_encoded_size(self, byte_length: int, array_spec: ArraySpec) -> int:
        raise NotImplementedError("compute_encoded_size")

    async def decode(
        self,
        chunk_bytes_and_specs: Iterable[tuple[Buffer | None, ArraySpec]],
    ) -> Iterable[NDBuffer | None]:
        raise NotImplementedError("decode")

    async def encode(
        self,
        chunk_arrays_and_specs: Iterable[tuple[NDBuffer | None, ArraySpec]],
    ) -> Iterable[Buffer | None]:
        raise NotImplementedError("encode")

    @cached_property
    def _has_transpose(self) -> bool:
        def contains_transpose(codecs: Iterable[Codec]) -> bool:
            return any(
                isinstance(codec, TransposeCodec)
                or (
                    isinstance(codec, ShardingCodec)
                    and contains_transpose(codec.codecs)
                )
                for codec in codecs
            )

        return isinstance(self.metadata, ArrayV3Metadata) and contains_transpose(
            self.metadata.codecs
        )

    async def read(
        self,
        batch_info: Iterable[
            tuple[ByteGetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
        ],
        out: NDBuffer,  # type: ignore
        drop_axes: tuple[int, ...] = (),  # FIXME: unused
    ) -> None:
        # Validation, translation and fallback must see the same batch.
        if not isinstance(batch_info, (list, tuple)):
            batch_info = list(batch_info)
        if not out.dtype.isnative:
            raise RuntimeError("Non-native byte order not supported")
        try:
            if self.impl is None:
                raise UnsupportedMetadataError()
            output = out.as_ndarray_like()
            # A byte write cannot update a MaskedArray's separate mask.
            if (
                not isinstance(output, np.ndarray)
                or not output.flags.c_contiguous
                or isinstance(output, np.ma.MaskedArray)
            ):
                raise UnsupportedBufferError()
            # NumPy can index a transposed view. Rust materializes the entire
            # transposed chunk before gathering even a few rows.
            if self.python_impl is not None and not drop_axes and self._has_transpose:
                for _, _, selection, _, _ in batch_info:
                    axes = selection if isinstance(selection, tuple) else (selection,)
                    if sum(isinstance(axis, np.ndarray) for axis in axes) == 1:
                        raise UnsupportedMetadataError("indexed read with transpose")
            self._raise_error_on_unsupported_batch_dtype(batch_info)
            # Rust writes native chunk bytes. Let NumPy handle dtype conversion.
            if (
                batch_info
                and batch_info[0][1].dtype.to_native_dtype().newbyteorder("=")
                != output.dtype
            ):
                raise UnsupportedDataTypeError()
            chunks_desc = make_chunk_info_for_rust_with_indices(
                batch_info,
                drop_axes,
                out.shape,
                indexed_reads=True,
            )
        except (
            UnsupportedMetadataError,
            UnsupportedBufferError,
            DiscontiguousArrayError,
            UnsupportedVIndexingError,
            UnsupportedDataTypeError,
            FillValueNoneError,
        ):
            if self.python_impl is None:
                raise
            await self.python_impl.read(batch_info, out, drop_axes)
            return None
        else:
            # Cancellation must either prevent the write or wait until Rust
            # releases the output. Only cancelled reads need another async wait.
            writer: Future[None] = Future()

            def read_into() -> None:
                if writer.set_running_or_notify_cancel():
                    try:
                        self.impl.retrieve_chunks_and_apply_index(
                            chunks_desc.chunk_info_with_indices,
                            output,
                            chunks_desc.coalescing,
                        )
                    finally:
                        writer.set_result(None)

            try:
                await asyncio.get_running_loop().run_in_executor(None, read_into)
            except asyncio.CancelledError:
                if not writer.cancel():
                    finished = asyncio.wrap_future(writer)
                    while not finished.done():
                        try:
                            await asyncio.shield(finished)
                        except asyncio.CancelledError:
                            continue
                raise
            return None

    async def write(
        self,
        batch_info: Iterable[
            tuple[ByteSetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
        ],
        value: NDBuffer,  # type: ignore
        drop_axes: tuple[int, ...] = (),
    ) -> None:
        try:
            if self.impl is None:
                raise UnsupportedMetadataError()
            _raise_error_on_non_host_buffer(value)
            self._raise_error_on_unsupported_batch_dtype(batch_info)
            chunks_desc = make_chunk_info_for_rust_with_indices(
                batch_info, drop_axes, value.shape
            )
        except (
            UnsupportedMetadataError,
            UnsupportedBufferError,
            DiscontiguousArrayError,
            UnsupportedVIndexingError,
            UnsupportedDataTypeError,
            FillValueNoneError,
        ):
            if self.python_impl is None:
                raise
            await self.python_impl.write(batch_info, value, drop_axes)
            return None
        else:
            value_np: NDArrayLike | np.ndarray = value.as_ndarray_like()
            if not value_np.dtype.isnative:
                value_np = np.ascontiguousarray(
                    value_np, dtype=value_np.dtype.newbyteorder("=")
                )
            elif not value_np.flags.c_contiguous:
                value_np = np.ascontiguousarray(value_np)
            await asyncio.to_thread(
                self.impl.store_chunks_with_indices,
                chunks_desc.chunk_info_with_indices,
                value_np,
                chunks_desc.write_empty_chunks,
            )
            return None

    def _raise_error_on_unsupported_batch_dtype(
        self,
        batch_info: Iterable[
            tuple[ByteSetter, ArraySpec, SelectorTuple, SelectorTuple, bool]
        ],
    ):
        # https://github.com/LDeakin/zarrs/blob/0532fe983b7b42b59dbf84e50a2fe5e6f7bad4ce/zarrs_metadata/src/v2_to_v3.rs#L289-L293 for VSUMm
        # Further, our pipeline does not support variable-length objects due to limitations on decode_into, so object/np.dtypes.StringDType is also out
        if any(
            info.dtype.to_native_dtype().kind in {"V", "S", "U", "M", "m", "O", "T"}
            for (_, info, _, _, _) in batch_info
        ):
            raise UnsupportedDataTypeError()
