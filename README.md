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

We export a `ZarrsCodecPipeline` class so that `zarr-python` can use the class but it is not meant to be instantiated and we do not guarantee the stability of its API beyond what is required so that `zarr-python` can use it.  Therefore, it is not documented here.

At the moment, we only support a subset of the `zarr-python` stores:

- [`LocalStore`](https://zarr.readthedocs.io/en/latest/api/zarr/storage/#zarr.storage.LocalStore) (local filesystem)
- [`ObjectStore`](https://zarr.readthedocs.io/en/latest/user-guide/storage/#object-store) (cloud storage)
- [`HTTPFileSystem`](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.implementations.http.HTTPFileSystem) via [`FsspecStore`](https://zarr.readthedocs.io/en/latest/api/zarr/storage/#zarr.storage.FsspecStore)

A `NotImplementedError` will be raised if a store is not supported.

### Configuration

`ZarrsCodecPipeline` options are exposed through `zarr.config`.

Standard `zarr.config` options control some functionality (see the defaults in the [config.py](https://github.com/zarr-developers/zarr-python/blob/main/src/zarr/core/config.py) of `zarr-python`):
- `threading.max_workers`: the maximum number of threads used internally by the `ZarrsCodecPipeline` on the Rust side for writes. Reads are scheduled by zarrs; see `codec_pipeline.read_workers` below.
  - Defaults to the number of threads in the global `rayon` thread pool if set to `None`, which is [typically the number of logical CPUs](https://docs.rs/rayon/latest/rayon/struct.ThreadPoolBuilder.html#method.num_threads).
- `array.write_empty_chunks`: whether or not to store empty chunks.
  - Defaults to false if `None`. Note that checking for emptiness has some overhead, see [here](https://docs.rs/zarrs/latest/zarrs/config/struct.Config.html#store-empty-chunks) for more info.

The `ZarrsCodecPipeline` specific options are:
- `codec_pipeline.chunk_concurrent_maximum`: the maximum number of chunks stored concurrently.
  - Defaults to the number of logical CPUs if `None`. It is constrained by `threading.max_workers` as well.
- `codec_pipeline.chunk_concurrent_minimum`: the minimum number of chunks stored concurrently when balancing chunk/codec concurrency.
  - Defaults to 4 if `None`. See [here](https://docs.rs/zarrs/latest/zarrs/config/struct.Config.html#chunk-concurrent-minimum) for more info.
- `codec_pipeline.validate_checksums`: enable checksum validation (e.g. with the CRC32C codec).
  - Defaults to `True`. See [here](https://docs.rs/zarrs/latest/zarrs/config/struct.Config.html#validate-checksums) for more info.
- `codec_pipeline.file_handle_cache_size`: the capacity of the filesystem store's file handle cache. If nonzero, files are kept open in a least-recently-used cache and reused across partial reads instead of being reopened per read, which cuts `open`/`stat`/`close` operations when many byte ranges are read from the same files, such as partial reads of sharded arrays. This is particularly beneficial on network filesystems (e.g. Lustre, NFS), where each metadata operation is a server round trip.
  - Defaults to `0` (disabled). Applies to filesystem stores. With `direct_io` enabled, the cached handles are opened with `O_DIRECT`.
  - On Linux without `direct_io`, a read of a file that is open in the cache, or one on a local file system whose path the kernel has looked up recently, is served from the page cache on a decode worker when its bytes are there. On a network file system (e.g. Lustre, NFS), opening a file may wait for the server, so only the files open in the cache are read this way.
  - Cached handles are invalidated on writes through this pipeline, but not on modification from anywhere else — and `zarr-python` itself is such a writer, since `resize`, `delete_dir` and metadata writes go through its own store. A cached handle can then still read a chunk file that has been deleted. Only enable this while nothing is modifying the array.
  - The cache is per `Array` object, not per process, so compare `file_handle_cache_size` times the number of open arrays against `ulimit -n` (on Linux, the store of an array on a local file system also keeps its root directory open). See [here](https://docs.rs/zarrs_filesystem/latest/zarrs_filesystem/struct.FilesystemStoreOptions.html#method.file_handle_cache_size) for more info.
- `codec_pipeline.read_buffer_pool_size`: the bytes of read buffers the filesystem store keeps for reuse by later reads of the same size (reads of 64 KiB or more), which spares concurrent reads allocating and freeing large buffers.
  - Defaults to 64 MiB per `Array` object, filled only by buffers in use at once; `0` disables it. Applies to filesystem stores without `direct_io`.
- Selections of uncompressed chunks (the `bytes` codec without a byte swap, alone or as the subchunk codec of a sharded array) are read from a filesystem store on Linux straight into the output array, without a read buffer, each chunk with one vectored read that reads through gaps of at most `read_gap_bytes`.
- `codec_pipeline.read_workers`, `decode_workers` and `read_ahead_bytes`: a read is one call into `zarrs`, which reads and decodes the chunks (shards) of a selection. Each is read per read call, and `0` or `None` means its default.
  - `read_workers`: the chunks (shards) in flight at once, each started on a reader thread, of a read of two or more chunks and more than half as many as `decode_workers` (so that each chunk would have a single decode worker). A chunk is first read without waiting for I/O while the store serves such reads (on Linux, a filesystem store's data in the page cache), then, if they would wait, with waiting. Decode steps of 64 KiB or more run on the decode workers, which then carry the chunk's read on, so no reader waits for its decodes; smaller ones run where the read is. Defaults to the number of cores, at least 64; `zarrs` caps it at 128.
  - A read of fewer chunks reads and decodes them on the decode workers, which they share.
  - `decode_workers`: how many chunks are decoded at once on the Rayon pool. Defaults to the number of Rayon threads.
  - `read_ahead_bytes`: the most bytes fetched for chunks in flight and not yet decoded. Defaults to 256 MiB.
- `codec_pipeline.read_gap_bytes`: byte ranges of one stored value this close are read as one request by a reader, for chunks whose reads wait for I/O (advanced, read per read call). Defaults to the store's hint: for a filesystem 64 KiB for a chunk the store found would block on the disk or could not check (e.g. on a network filesystem such as Lustre without `file_handle_cache_size`), else 4 KiB; 64 KiB for HTTP and object stores. `0` merges only touching ranges. A chunk served without waiting (from the page cache) is always read as the store hints (4 KiB for a filesystem).
- `codec_pipeline.kept_decode_buffer_bytes`: a read of part of a compressed chunk (e.g. some rows of a `zstd` chunk) decodes the chunk whole, into a buffer that a thread kept from such a read of a chunk of the same size, if the decoded chunk is at most this many bytes, rather than into a new allocation each time (read per read call). The thread that drops a decoded chunk keeps its buffer, one per thread, so at most this many bytes per thread. Defaults to 8 MiB; `0` keeps none.
- `codec_pipeline.direct_io`: enable `O_DIRECT` read/write, needs support from the operating system (currently only Linux) and file system.
  - Defaults to `False`.
- `codec_pipeline.strict`: raise exceptions for unsupported operations instead of falling back to the default codec pipeline of `zarr-python`.
  - Defaults to `False`.

A read of a sharded array keeps each shard's index for the life of the array if it was opened with `mode="r"`, so later reads of the shard read only its data (the indexes take 16 bytes per inner chunk of each shard read). As with `file_handle_cache_size`, this assumes nothing else modifies the array.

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
        "read_buffer_pool_size": None,
        "read_workers": None,
        "decode_workers": None,
        "read_ahead_bytes": None,
        "read_gap_bytes": None,
        "kept_decode_buffer_bytes": None,
        "direct_io": False,
        "strict": False,
    },
})
```

If the `ZarrsCodecPipeline` is pickled, and then un-pickled, and during that time one of `chunk_concurrent_minimum`, `chunk_concurrent_maximum`, or `num_threads` has changed, the newly un-pickled version will pick up the new value.  However, once a `ZarrsCodecPipeline` object has been instantiated, these values are then fixed. The read options (`read_workers` and those after it above) are read on every read.  This may change in the future as guidance from the `zarr` community becomes clear.

## Concurrency

Concurrency can be classified into two types:
- chunk (outer) concurrency: the number of chunks retrieved/stored concurrently.
  - This is chosen automatically based on various factors, such as the chunk size and codecs.
  - For writes, it is constrained between `codec_pipeline.chunk_concurrent_minimum` and `codec_pipeline.chunk_concurrent_maximum`; reads are scheduled by `zarrs` (see `read_workers` and `decode_workers`).
- codec (inner) concurrency: the number of threads encoding/decoding a chunk.
  - This is chosen automatically in combination with the chunk concurrency.

The product of the chunk and codec concurrency will approximately match `threading.max_workers`.

Chunk concurrency is typically favored because:
- parallel encoding/decoding can have a high overhead with some codecs, especially with small chunks, and
- it is advantageous to retrieve/store multiple chunks concurrently, especially with high latency stores.

`zarrs-python` will often favor codec concurrency with sharded arrays, as they are well suited to codec concurrency.

## Multiprocessing

Use the `spawn` or `forkserver` start method. A process that has used `zarrs-python` raises a `RuntimeError` in a child it forks when the child opens, reads or writes an array, since the worker threads do not survive the fork.

## Supported Indexing Methods

The following methods will trigger use with the old zarr-python pipeline:

1. Any `oindex` or `vindex` integer `np.ndarray` indexing with dimensionality >=3 i.e.,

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


Furthermore, using anything except contiguous (i.e., slices or consecutive integer) `np.ndarray` for numeric data will fall back to the default `zarr-python` implementation.

Please file an issue if you believe we have more holes in our coverage than we are aware of or you wish to contribute!  For example, we have an [issue in zarrs for integer-array indexing](https://github.com/LDeakin/zarrs/issues/52) that would unblock a lot the use of the rust pipeline for that use-case (very useful for mini-batch training perhaps!).

Further, any codecs not supported by `zarrs` will also automatically fall back to the python implementation.
