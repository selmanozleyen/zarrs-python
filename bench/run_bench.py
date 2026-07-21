"""Run the vindex benchmark.

Two data sources:
  --store PATH   : an existing anndata zarr (its X is CSR) -- e.g. a real tahoe plate on Lustre.
                   Correctness is checked by cross-method agreement (no in-memory ground truth).
  (default)      : generate a sharded CSR store with annbatch write_sharded defaults.

Trustworthiness controls (per adversarial review):
- records the zarrs-python git SHA + dirty state and the resolved thread budget, so a number is
  never misattributed to an unknown build / thread count;
- pins thread pools equally for all methods (set the *_NUM_THREADS env before launching python,
  and zarr threading.max_workers here);
- reports a single COLD first-touch read (first access on a fresh node) separately from the WARM
  median -- honest framing on a shared Lustre node where caches cannot be dropped without root.
"""

from __future__ import annotations

import argparse
import os
import subprocess

import zarr


def _git_sha() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        sha = subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", here, "status", "--porcelain"], text=True).strip()
        return f"{sha}{'-dirty' if dirty else ''}"
    except Exception:  # noqa: BLE001
        pass
    # Fallback for non-git checkouts (e.g. rsync'd to a cluster without .git): a committed marker.
    marker = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".build_sha")
    try:
        with open(marker) as f:
            return f.read().strip() + "-nogit"
    except OSError:
        return os.environ.get("ZARRS_BUILD_SHA", "unknown")


def _thread_env() -> dict:
    keys = ["RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"]
    return {k: os.environ.get(k, "unset") for k in keys}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--store", default=None, help="existing anndata zarr (X is CSR); e.g. a tahoe plate")
    p.add_argument("--n-obs", type=int, default=50_000)
    p.add_argument("--n-var", type=int, default=5_000)
    p.add_argument("--density", type=float, default=0.02)
    p.add_argument("--n-rows", type=int, default=1024)
    p.add_argument("--pattern", default="random", choices=["random", "contiguous", "clustered", "duplicate"])
    p.add_argument("--shard-size", default="1GB")
    p.add_argument("--repeats", type=int, default=25)
    p.add_argument("--max-threads", type=int, default=None, help="zarr threading.max_workers (match SLURM -c)")
    p.add_argument("--http-latency-ms", type=float, default=None,
                   help="serve the store over a local HTTP object-store that sleeps this many ms "
                        "per GET (EXPERIMENTAL: hits zarrs Rust HTTP-client friction for sharded arrays)")
    p.add_argument("--read-latency-ms", type=float, default=None,
                   help="add this many ms to every array read (async _get_selection) -> reproduces "
                        "the cluster's latency-bound regime where data+indices concurrency matters")
    p.add_argument("--tmp", default=os.environ.get("BENCH_TMP", "/tmp/vindex_bench"))
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--file-handle-cache-size", type=int, default=None,
                   help="override codec_pipeline.file_handle_cache_size (0=off); the fd-cache "
                        "(zarrs #422) A/B knob. Unset = pipeline default.")
    args = p.parse_args()

    if args.max_threads:
        zarr.config.set({"threading.max_workers": args.max_threads})
    if args.file_handle_cache_size is not None:
        zarr.config.set({"codec_pipeline.file_handle_cache_size": args.file_handle_cache_size})

    from bench import BenchConfig, format_table, run

    coarse = os.environ.get("ZARRS_VINDEX_COARSE") == "1"
    print(f"[env] zarrs_git={_git_sha()} vindex_mode={'COARSE(per-shard)' if coarse else 'PERRUN(per-run)'} "
          f"fd_cache={args.file_handle_cache_size} "
          f"threads={_thread_env()} zarr.max_workers={zarr.config.get('threading.max_workers', None)}")

    if args.store:
        store = args.store
        X = None
        print(f"[data] store={store} (cross-method correctness; no in-memory truth)")
    else:
        from _data import make_sparse_csr, write_sharded_csr

        os.makedirs(args.tmp, exist_ok=True)
        store = os.path.join(args.tmp, f"csr_{args.n_obs}x{args.n_var}_d{args.density}_s{args.shard_size}.zarr")
        X = make_sparse_csr(args.n_obs, args.n_var, args.density, seed=1)
        if not (args.reuse and os.path.exists(store)):
            info = write_sharded_csr(store, X, shard_size=args.shard_size)
            print(f"[data] {info.n_obs}x{info.n_var} nnz={info.nnz} avg_nnz/row={info.nnz/info.n_obs:.1f} "
                  f"chunks={info.data_chunks} shards={info.data_shards} idx_dtype={info.indices_dtype}")

    cfg = BenchConfig(n_rows=args.n_rows, repeats=args.repeats, pattern=args.pattern)
    print(f"[bench] pattern={cfg.pattern} n_rows={cfg.n_rows} repeats={cfg.repeats}\n")

    if args.read_latency_ms is not None:
        from _latency_store import inject_read_latency

        print(f"[latency] +{args.read_latency_ms}ms per array read (async _get_selection)")
        with inject_read_latency(args.read_latency_ms):
            results = run(store, X, cfg)
    elif args.http_latency_ms is not None:
        # Serve the on-disk store over a latency-injecting HTTP object-store and read through it.
        from _latency_store import LatencyServer
        from zarr.storage import FsspecStore

        tmp_root = args.tmp if not args.store else os.path.dirname(store)
        rel = os.path.relpath(store, tmp_root)
        with LatencyServer(tmp_root, args.http_latency_ms) as srv:
            url = srv.url(rel)
            print(f"[http] latency={args.http_latency_ms}ms/GET url={url}")
            store_obj = FsspecStore.from_url(url, read_only=True)
            results = run(store_obj, X, cfg)
    else:
        results = run(store, X, cfg)

    print(format_table(results))
    print("\n[note] B.annbatch-multibasic reads data+indices concurrently (asyncio.gather); "
          "A and C read sequentially -> B is flattered. Native (C) figures are a conservative bound.")


if __name__ == "__main__":
    main()
