# zarrs-python

[![PyPI](https://img.shields.io/pypi/v/zarrs.svg)](https://pypi.org/project/zarrs)
[![Downloads](https://static.pepy.tech/badge/zarrs/month)](https://pepy.tech/project/zarrs)
[![Downloads](https://static.pepy.tech/badge/zarrs)](https://pepy.tech/project/zarrs)
[![Stars](https://img.shields.io/github/stars/zarrs/zarrs-python?style=flat&logo=github&color=yellow)](https://github.com/zarrs/zarrs-python/stargazers)
![CI](https://github.com/zarrs/zarrs-python/actions/workflows/ci.yml/badge.svg)
![CD](https://github.com/zarrs/zarrs-python/actions/workflows/cd.yml/badge.svg)

This project serves as a bridge between [`zarrs`](https://docs.rs/zarrs/latest/zarrs/) (Rust) and [`zarr`](https://zarr.readthedocs.io/en/latest/index.html) (`zarr-python`) via [`PyO3`](https://pyo3.rs/v0.22.3/).  The main goal of the project is to speed up i/o (see [`zarr_benchmarks`](https://github.com/LDeakin/zarr_benchmarks)).

To use the project, simply install our package `zarrs` from PyPI (which depends on `zarr-python>=3.0.0`), and run:

```python
import zarr

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
```

You can then use your `zarr` as normal (with some caveats)!

## API

We export a `ZarrsCodecPipeline` class so that `zarr-python` can use the class but it is not meant to be instantiated and we do not guarantee the stability of its API beyond what is required so that `zarr-python` can use it.  Therefore, its methods are not documented.

At the moment, we only support a subset of the `zarr-python` stores:

- [`LocalStore`](https://zarr.readthedocs.io/en/latest/api/zarr/storage/#zarr.storage.LocalStore) (local filesystem)
- [`ObjectStore`](https://zarr.readthedocs.io/en/latest/user-guide/storage/#object-store) (cloud storage)
- [`HTTPFileSystem`](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.implementations.http.HTTPFileSystem) via [`FsspecStore`](https://zarr.readthedocs.io/en/latest/api/zarr/storage/#zarr.storage.FsspecStore)

A `NotImplementedError` will be raised if a store is not supported.

### Configuration

`ZarrsCodecPipeline` options are exposed through `zarr.config`.

Standard `zarr.config` options control some functionality (see the defaults in the [config.py](https://github.com/zarr-developers/zarr-python/blob/main/src/zarr/core/config.py) of `zarr-python`):
- `threading.max_workers`: the target thread count for writes and the default width of each read stage.
  - Defaults to the number of threads in the global `rayon` thread pool if set to `None`, which is [typically the number of logical CPUs](https://docs.rs/rayon/latest/rayon/struct.ThreadPoolBuilder.html#method.num_threads).
- `array.write_empty_chunks`: whether or not to store empty chunks.
  - Defaults to false if `None`. Note that checking for emptiness has some overhead, see [here](https://docs.rs/zarrs/latest/zarrs/config/struct.Config.html#store-empty-chunks) for more info.

The `ZarrsCodecPipeline` specific options are:
- `codec_pipeline.chunk_concurrent_maximum`: the concurrency limit for chunk writes. It also caps the default reader count for slice and indexed reads.
  - Defaults to the number of logical CPUs if `None`. It is constrained by `threading.max_workers` as well.
- `codec_pipeline.chunk_concurrent_minimum`: the minimum number of chunks stored concurrently when balancing write concurrency.
  - Defaults to 4 if `None`. See [here](https://docs.rs/zarrs/latest/zarrs/config/struct.Config.html#chunk-concurrent-minimum) for more info.
- `codec_pipeline.validate_checksums`: enable checksum validation (e.g. with the CRC32C codec).
  - Defaults to `True`. See [here](https://docs.rs/zarrs/latest/zarrs/config/struct.Config.html#validate-checksums) for more info.
- `codec_pipeline.file_handle_cache_size`: the capacity of the filesystem store's file handle cache. If nonzero, files are kept open in a least-recently-used cache and reused across partial reads instead of being reopened per read, which cuts `open`/`stat`/`close` operations when many byte ranges are read from the same files, such as partial reads of sharded arrays. This is particularly beneficial on network filesystems (e.g. Lustre, NFS), where each metadata operation is a server round trip.
  - Defaults to `0` (disabled). Only applies to filesystem stores, and has no effect when `direct_io` is enabled.
  - Cached handles are invalidated on writes through this pipeline, but not on modification from anywhere else — and `zarr-python` itself is such a writer, since `resize`, `delete_dir` and metadata writes go through its own store. A cached handle can then still read a chunk file that has been deleted. Only enable this while nothing is modifying the array.
  - The cache is per `Array` object, not per process, so compare `file_handle_cache_size` times the number of open arrays against `ulimit -n`. See [here](https://docs.rs/zarrs_filesystem/latest/zarrs_filesystem/struct.FilesystemStoreOptions.html#method.file_handle_cache_size) for more info.
- `codec_pipeline.direct_io`: enable `O_DIRECT` read/write, needs support from the operating system (currently only Linux) and file system.
  - Defaults to `False`.
- `codec_pipeline.strict`: raise exceptions for unsupported operations instead of falling back to the default codec pipeline of `zarr-python`.
  - Defaults to `False`.

For example:
```python
zarr.config.set({
    "threading.max_workers": None,
    "array.write_empty_chunks": False,
    "codec_pipeline": {
        "path": "zarrs.ZarrsCodecPipeline",
        "validate_checksums": True,
        "chunk_concurrent_maximum": None,
        "chunk_concurrent_minimum": 4,
        "file_handle_cache_size": 0,
        "direct_io": False,
        "strict": False,
    },
})
```

If the `ZarrsCodecPipeline` is pickled, and then un-pickled, and during that time one of `chunk_concurrent_minimum`, `chunk_concurrent_maximum`, or `num_threads` has changed, the newly un-pickled version will pick up the new value.  However, once a `ZarrsCodecPipeline` object has been instantiated, these values are then fixed.  This may change in the future as guidance from the `zarr` community becomes clear.

## Concurrency

Give the pipeline exclusive use of the output until the read finishes. Cancelling a read waits for any running Rust worker to finish writing to the output.

After initializing the pipeline, start child processes with `spawn` or `forkserver`. A forked child cannot use the parent's worker threads, so the pipeline raises an error in the child.

### Slice and indexed reads

Ordinary slices and supported orthogonal reads with one integer vector use separate read and decode workers. Repeated and unordered source indices are allowed. The fast path needs a single vector with slices on the other axes. Older zarr releases may expand the selection into multiple arrays, which can require Python fallback. Workers can share a fetched inner chunk across multiple output positions. For local reads that need no decoding, the driver bounds the requested bytes within each inner chunk for both slices and integer vectors. For raw integer rows, the driver plans contiguous source runs in file order. Within a projection, repeated rows share the fetched bytes and keep all their output positions. This applies when the leading axes each select a single position within the inner chunk and the trailing axes cover its full width. Other indexed layouts still use a bounding window. A narrow selection can therefore touch every inner chunk while reading only a few rows. Compressed reads still fetch complete encoded inner chunks. The array's `sharding_coalesce_max_gap_bytes` limits every merge. On local files, if either side is a partial raw window, the pipeline takes the smaller of this limit and `local_uncompressed_partial_max_gap_bytes` when set. This also applies to multiple windows in an unsharded chunk. The array's `sharding_coalesce_max_bytes` still limits the merged request size.

Configure the stages before opening the array. Their limits are independent, so one reader and one decoder can run simultaneously even when `threading.max_workers` is one.

| Setting | Default | Scope |
| --- | --- | --- |
| `codec_pipeline.read_workers` | `None` | Use the smaller of the thread count and chunk maximum for blocking reader threads or outstanding async requests. Zero raises `ValueError`. |
| `codec_pipeline.decode_workers` | `None` | Use the thread count for decode and output workers. Zero raises `ValueError`. |
| `codec_pipeline.read_ahead_bytes` | 512 MiB | Estimated in-flight bytes per batch. Ranges count merged gaps. Whole unsharded chunks count their decoded size. A larger buffered request can run alone. Zero raises `ValueError`. |
| `codec_pipeline.kept_decode_buffer_bytes` | 512 MiB | Total capacity of idle decode buffers shared by live pipelines with this setting in one process. Zero disables retention. |
| `codec_pipeline.uncompressed_split_min_avg_gap_bytes` | 64 KiB | For local raw integer reads, split eligible increasing indices into slices only if the average number of skipped bytes between consecutive runs exceeds this value. Zero disables this extra check. |
| `codec_pipeline.local_max_coalesced_bytes` | 1 MiB | Additional limit on merged local file reads, including gaps. Set to `None` to use only the array limit. |
| `codec_pipeline.local_uncompressed_partial_max_gap_bytes` | OS page size | Additional gap limit for partial raw windows on local files only. Zero merges only touching or overlapping ranges. Set to `None` to inherit the ordinary gap. |
| `codec_pipeline.shard_index_cache_size` | 0 | Approximate number of decoded shard indexes retained per read-only pipeline. Only enable this for immutable data. Writable pipelines always bypass this cache. |

For local shards, the reader fetches the index on a cache miss, then schedules the selected payload ranges. A full shard can require multiple file opens when the file handle cache is disabled. Keep the shard stable during a read because replacing it between the index and payload requests can invalidate the offsets. Remote stores can fetch a fully covered shard in a single request.

For a single local raw slice, the driver checks the bytes skipped between rows before widening the read. A gap above the effective limit keeps the rows separate. For example, reading one uint8 column of a 64 × 1,048,576 chunk with a 16 KiB gap limit requests 64 individual bytes. The OS may load larger pages. A column of a 2,048-wide int32 chunk skips only 8,188 bytes per row, so the driver can group rows into larger windows.

The scratch limit applies across all decode workers, regardless of `decode_workers`. Memory is allocated on demand. A worker takes a buffer out of the cache before decoding and returns it only if its capacity fits the remaining budget. Active decodes, encoded reads and output arrays use additional memory. Pipelines with different limits use separate caches. The cache is released when its last pipeline closes.

For example, with 4 KiB rows, `a.oindex[[2, 3, 18, 19], :]` skips 14 rows (56 KiB) between two runs. The default 64 KiB split threshold keeps the vector. A 16 KiB threshold produces two slices. The split check requires strictly increasing indices and enough skipped bytes to cover the descriptor cost. Ordinary slices and compressed chunks bypass it.

Both representations use the same gap and size limits. When the array permits a 56 KiB gap and the combined span fits, a 16 KiB partial limit keeps those reads separate and a 64 KiB partial limit combines them. An array gap limit of zero keeps them separate in either case. The reader count does not change either limit. It can still affect the initial windows of a noncontiguous unsharded slice.

Local file reads use the smaller of the array's `sharding_coalesce_max_bytes` and the pipeline's `local_max_coalesced_bytes`. With two adjacent 8 MiB chunks, the default 1 MiB local limit keeps both reads independent. A single contiguous run can exceed either limit. The filesystem may issue multiple system calls for one merged request if its destination list exceeds platform limits. To let the array alone decide the maximum merged size, configure the pipeline before opening the array.

```python
with zarr.config.set({"codec_pipeline.local_max_coalesced_bytes": None}):
    a = zarr.open_array(path, mode="r")
```

Remote stores with range support use the array's `sharding_coalesce_max_gap_bytes` for uncompressed slices and eligible integer rows, including those inside shards. The driver splits a window where the gap exceeds that limit. For example, `a[:, :1]` on a 64 × 4,194,304 byte array with 4 MiB rows and a 1 MiB gap limit requests 64 individual bytes. Nearby rows can share a request. Compressed reads still fetch whole encoded chunks. Callers without array coalescing settings get 1 MiB for both the gap and the merged size.

### Writes

Concurrency can be classified into two types:
- chunk (outer) concurrency: the number of chunks retrieved/stored concurrently.
  - This is chosen automatically based on various factors, such as the chunk size and codecs.
  - It is constrained between `codec_pipeline.chunk_concurrent_minimum` and `codec_pipeline.chunk_concurrent_maximum` for operations involving multiple chunks.
- codec (inner) concurrency: the number of threads encoding/decoding a chunk.
  - This is chosen automatically in combination with the chunk concurrency.

The product of the chunk and codec concurrency will approximately match `threading.max_workers`.

Chunk concurrency is typically favored because:
- parallel encoding/decoding can have a high overhead with some codecs, especially with small chunks, and
- it is advantageous to retrieve/store multiple chunks concurrently, especially with high latency stores.

`zarrs-python` will often favor codec concurrency with sharded arrays, as they are well suited to codec concurrency.

## Supported Indexing Methods

The following methods will trigger use with the old zarr-python pipeline:

1. Multiple integer-vector axes in three or more dimensions, e.g.

   ```python
   arr[np.array([...]), :, np.array([...])]
   arr[np.array([...]), np.array([...]), np.array([...])]
   arr[np.array([...]), np.array([...]), np.array([...])] = ...
   arr.oindex[np.array([...]), np.array([...]), np.array([...])] = ...
   ```

2. Any `vindex` or `oindex` discontinuous integer `np.ndarray` indexing for writes in 2D

   ```python
   arr[np.array([0, 5]), :] = ...
   arr.oindex[np.array([0, 5]), :] = ...
   ```

3. `vindex` writes in 2D where both indexers are integer `np.ndarray` indices i.e.,

   ```python
   arr[np.array([...]), np.array([...])] = ...
   ```

4. Ellipsis indexing.  We have tested some, but others fail even with `zarr-python`'s default codec pipeline.  Thus for now we advise proceeding with caution here.

   ```python
   arr[0:10, ..., 0:5]
   ```


Reads into non-C-contiguous buffers or buffers requiring dtype conversion use the Python fallback when enabled.

One integer-vector axis can contain gaps, repeated values and arbitrary order. A transpose codec on an indexed read normally triggers the Python fallback. Strict mode can run indexed transpose reads through Rust.

Further, any codecs not supported by `zarrs` will also automatically fall back to the python implementation.
