# Vendored dependencies

## `zarrs_filesystem`

A patched copy of the published `zarrs_filesystem` **0.3.9** crate (paired with
`zarrs` 0.23.13), with **only** the changes from upstream PR
[zarrs/zarrs#422](https://github.com/zarrs/zarrs/pull/422) applied:

- `FilesystemStoreOptions::file_handle_cache_size(usize)` — opt-in LRU of open file
  handles reused across `get_partial_many`, so a scattered read of a sharded array does
  ~1 `open`+`stat` per **shard file** instead of per **inner-chunk byte range**. Big win
  on network filesystems (Lustre/NFS) where each metadata op is a server round trip.
- `lru = "0.16.0"` dependency added.
- Cache invalidation hooks on `set`/`erase`/`erase_prefix`.

Wired into `zarrs-python` via `[patch.crates-io]` in the root `Cargo.toml`, and exposed
through the `codec_pipeline.file_handle_cache_size` zarr config key (see
`python/zarrs/pipeline.py`).

### Why vendored instead of a version bump

PR #422 is merged but **unreleased** — it exists only on `zarrs` main (`0.24.0-dev`),
which also carries an unrelated codec-trait refactor that does not build against the rest
of `zarrs-python`. Vendoring the single-file patch onto the released 0.23.13 base keeps
the codec code untouched and gives a stable, reproducible build for benchmarking.

### Removing this vendored crate

Once a `zarrs` release contains #422 (a 0.23.x backport, or 0.24.0 final once the codec
API is reconciled), delete `vendor/zarrs_filesystem`, drop the `[patch.crates-io]` entry,
and bump the `zarrs` version pin. No zarrs-python source changes are needed — the option
is already wired.
