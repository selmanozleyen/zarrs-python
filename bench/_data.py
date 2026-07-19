"""Data generation for the zarrs-python vindex benchmark.

Produces a sharded CSR sparse zarr store using annbatch's ``write_sharded``
DEFAULTS (n_obs_per_chunk=64, shard_size="1GB", Blosc lz4 clevel3 shuffle),
i.e. exactly the layout cf-train converts Tahoe plates into.

The "sparse sparse" regime (low density) is the first target: few nnz per row,
so a random row gather touches many shards for little useful data -- the
adversarial case for read amplification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class CsrStoreInfo:
    path: str
    n_obs: int
    n_var: int
    density: float
    nnz: int
    dtype: str
    # actual layout picked by annbatch for the flat data/indices arrays
    data_chunks: tuple[int, ...]
    data_shards: tuple[int, ...] | None
    indices_dtype: str

    def save(self) -> None:
        Path(self.path).with_suffix(".info.json").write_text(json.dumps(asdict(self), indent=2))


def make_sparse_csr(
    n_obs: int,
    n_var: int,
    density: float,
    *,
    dtype: str = "float32",
    seed: int = 0,
) -> sp.csr_matrix:
    """Random CSR with roughly ``density`` fraction nonzero, reproducible.

    Uses per-row Poisson nnz so rows have variable length (realistic for
    single-cell counts) rather than scipy.random's uniform-per-row.
    """
    rng = np.random.default_rng(seed)
    avg_nnz = max(1, int(round(density * n_var)))
    row_nnz = rng.poisson(avg_nnz, size=n_obs).clip(0, n_var)
    indptr = np.empty(n_obs + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(row_nnz, out=indptr[1:])
    total = int(indptr[-1])
    indices = np.empty(total, dtype=np.int64)
    for r in range(n_obs):
        s, e = indptr[r], indptr[r + 1]
        if e > s:
            indices[s:e] = np.sort(rng.choice(n_var, size=e - s, replace=False))
    data = rng.standard_normal(total).astype(dtype)
    X = sp.csr_matrix((data, indices, indptr), shape=(n_obs, n_var))
    X.sort_indices()
    return X


def write_sharded_csr(
    path: str | Path,
    X: sp.csr_matrix,
    *,
    n_obs_per_chunk: int = 64,
    shard_size: str = "1GB",
) -> CsrStoreInfo:
    """Write X to a sharded zarr store via annbatch write_sharded defaults."""
    import zarr
    import anndata as ad
    from annbatch.io import write_sharded

    path = Path(path)
    if path.exists():
        import shutil

        shutil.rmtree(path)

    adata = ad.AnnData(X=X)
    g = zarr.open_group(str(path), mode="w")
    write_sharded(g, adata, n_obs_per_chunk=n_obs_per_chunk, shard_size=shard_size)

    # Introspect the actual flat-array layout annbatch chose.
    xg = zarr.open_group(str(path), mode="r")["X"]
    data_arr = xg["data"]
    info = CsrStoreInfo(
        path=str(path),
        n_obs=X.shape[0],
        n_var=X.shape[1],
        density=float(X.nnz) / (X.shape[0] * X.shape[1]),
        nnz=int(X.nnz),
        dtype=str(X.dtype),
        data_chunks=tuple(int(c) for c in data_arr.chunks),
        data_shards=(tuple(int(s) for s in data_arr.shards) if data_arr.shards else None),
        indices_dtype=str(xg["indices"].dtype),
    )
    info.save()
    return info


if __name__ == "__main__":
    # tiny smoke test of data gen (no zarrs needed)
    X = make_sparse_csr(1000, 2000, density=0.02, seed=1)
    print("csr", X.shape, "nnz", X.nnz, "avg nnz/row", X.nnz / X.shape[0])
