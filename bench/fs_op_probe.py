"""Probe: what file syscalls does the zarrs FILESYSTEM store actually issue for a
scattered CSR row gather? Run under strace on a real Lustre plate to measure
open/stat/pread amplification vs. the useful chunks/shards touched.

On Lustre every open/stat is a metadata-server round-trip, so a stat-per-access
(the filesystem analog of the object-store HEAD-per-access the I/O session saw over
HTTP) would be real amplification here. This script does ONE cold gather and prints
the analytic useful counts; the sbatch straces it and tallies syscalls per shard file.
"""

from __future__ import annotations

import argparse

import numpy as np
import zarr

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})


def main() -> None:
    import importlib.metadata as im

    import zarrs

    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True)
    p.add_argument("--n-rows", type=int, default=1024)
    p.add_argument("--max-threads", type=int, default=6)
    p.add_argument(
        "--file-handle-cache-size",
        type=int,
        default=None,
        help="Override codec_pipeline.file_handle_cache_size (0 disables). "
        "Leave unset to use the pipeline default. The A/B knob for #422.",
    )
    args = p.parse_args()
    zarr.config.set({"threading.max_workers": args.max_threads})
    if args.file_handle_cache_size is not None:
        zarr.config.set(
            {"codec_pipeline.file_handle_cache_size": args.file_handle_cache_size}
        )

    print(
        f"[probe] zarrs={im.version('zarrs')} file={zarrs.__file__} "
        f"file_handle_cache_size={args.file_handle_cache_size}",
        flush=True,
    )
    g = zarr.open_group(args.store, mode="r")["X"]
    data = g["data"]
    indptr = g["indptr"][...]
    rows = np.sort(np.random.default_rng(0).choice(len(indptr) - 1, args.n_rows, replace=False))
    gather = np.concatenate([np.arange(indptr[r], indptr[r + 1]) for r in rows]).astype(np.int64)

    chunk_len = int(data.chunks[0])
    shard_len = int(data.shards[0]) if data.shards else chunk_len
    useful_chunks = int(np.unique(gather // chunk_len).size)
    useful_shards = int(np.unique(gather // shard_len).size)
    inner_per_shard = shard_len // chunk_len if shard_len else 1
    print(
        f"[probe] USEFUL n_rows={args.n_rows} gather_elems={gather.size} "
        f"useful_data_chunks={useful_chunks} useful_data_shards={useful_shards} "
        f"chunk_len={chunk_len} shard_len={shard_len} inner_chunks_per_shard={inner_per_shard}",
        flush=True,
    )
    print("[probe] MARKER_GATHER_START", flush=True)
    d = data.get_coordinate_selection(gather)
    i = g["indices"].get_coordinate_selection(gather)
    print(f"[probe] MARKER_GATHER_END data={d.size} indices={i.size}", flush=True)


if __name__ == "__main__":
    main()
