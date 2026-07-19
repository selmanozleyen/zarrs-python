"""Engine-independent metrics for the vindex benchmark.

Two things a skeptical reviewer demands beyond wall-clock:

1. Fallback detection -- proof that the zarrs Rust path (not python-zarr) served
   the read. Any fallback routes through ``BatchedCodecPipeline.read``; we count
   calls to it globally.

2. Read amplification -- for a scattered gather over a chunked/sharded 1-D array,
   how many chunks/shards must be fetched vs. how many elements are actually
   wanted. This is layout arithmetic, independent of which engine reads, so it
   compares native-vindex vs. annbatch-coalesce vs. fallback on equal footing.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np


@contextlib.contextmanager
def count_fallbacks():
    """Yield a 1-element list whose [0] is the number of python-zarr fallbacks."""
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    counter = [0]
    orig = BatchedCodecPipeline.read

    async def counting_read(self, *args, **kwargs):
        counter[0] += 1
        return await orig(self, *args, **kwargs)

    BatchedCodecPipeline.read = counting_read
    try:
        yield counter
    finally:
        BatchedCodecPipeline.read = orig


def flat_gather_index(indptr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Flat index into the CSR data/indices arrays for the given rows.

    This is exactly anndata's ``as_np_indptr`` (sparse_dataset.py get_compressed_vectors):
    concat of arange(indptr[r], indptr[r+1]) over rows.
    """
    pieces = [np.arange(indptr[r], indptr[r + 1]) for r in rows]
    if not pieces:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(pieces).astype(np.int64)


@dataclass(frozen=True)
class Amplification:
    useful_elems: int
    chunks_touched: int
    chunk_elems_fetched: int  # chunks_touched * chunk_len
    chunk_amplification: float  # fetched / useful
    shards_touched: int | None
    shard_elems_fetched: int | None
    shard_amplification: float | None


def amplification(
    gather_idx: np.ndarray,
    array_len: int,
    chunk_len: int,
    shard_len: int | None,
) -> Amplification:
    """Distinct chunks/shards touched by a flat gather, and the bytes wasted.

    A chunk/shard is the atomic fetch+decode unit; touching any element in it
    forces fetching the whole unit. useful=len(gather_idx); fetched=units*len.
    """
    useful = int(gather_idx.size)
    if useful == 0:
        return Amplification(0, 0, 0, 0.0, 0, 0, 0.0)

    chunk_ids = np.unique(gather_idx // chunk_len)
    chunks_touched = int(chunk_ids.size)
    chunk_fetched = chunks_touched * chunk_len
    amp = Amplification(
        useful_elems=useful,
        chunks_touched=chunks_touched,
        chunk_elems_fetched=chunk_fetched,
        chunk_amplification=chunk_fetched / useful,
        shards_touched=None,
        shard_elems_fetched=None,
        shard_amplification=None,
    )
    if shard_len:
        shard_ids = np.unique(gather_idx // shard_len)
        shards_touched = int(shard_ids.size)
        shard_fetched = shards_touched * shard_len
        amp = Amplification(
            **{
                **amp.__dict__,
                "shards_touched": shards_touched,
                "shard_elems_fetched": shard_fetched,
                "shard_amplification": shard_fetched / useful,
            }
        )
    return amp
