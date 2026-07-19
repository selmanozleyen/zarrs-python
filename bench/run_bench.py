"""Run the vindex benchmark on a freshly-written sharded CSR store."""

from __future__ import annotations

import argparse
import os

from _data import make_sparse_csr, write_sharded_csr
from bench import BenchConfig, format_table, run


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-obs", type=int, default=50_000)
    p.add_argument("--n-var", type=int, default=5_000)
    p.add_argument("--density", type=float, default=0.02)
    p.add_argument("--n-rows", type=int, default=256)
    p.add_argument("--pattern", default="random", choices=["random", "contiguous", "clustered"])
    p.add_argument("--shard-size", default="4MB")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--tmp", default=os.environ.get("BENCH_TMP", "/tmp/vindex_bench"))
    p.add_argument("--reuse", action="store_true", help="reuse existing store if present")
    args = p.parse_args()

    os.makedirs(args.tmp, exist_ok=True)
    store = os.path.join(args.tmp, f"csr_{args.n_obs}x{args.n_var}_d{args.density}_s{args.shard_size}.zarr")

    X = make_sparse_csr(args.n_obs, args.n_var, args.density, seed=1)
    if args.reuse and os.path.exists(store):
        print(f"[reuse] {store}")
    else:
        info = write_sharded_csr(store, X, shard_size=args.shard_size)
        print(
            f"[data] {info.n_obs}x{info.n_var} nnz={info.nnz} avg_nnz/row={info.nnz/info.n_obs:.1f} "
            f"chunks={info.data_chunks} shards={info.data_shards} idx_dtype={info.indices_dtype}"
        )

    cfg = BenchConfig(n_rows=args.n_rows, repeats=args.repeats, pattern=args.pattern)
    print(f"[bench] pattern={cfg.pattern} n_rows={cfg.n_rows} repeats={cfg.repeats}\n")
    results = run(store, X, cfg)
    print(format_table(results))


if __name__ == "__main__":
    main()
