"""GIL-availability canary for the py.detach partial-decoder-assembly move.

The move's benefit is not single-thread wall-clock (flat) but that the cold,
high-latency shard-index reads during partial-decoder assembly RELEASE the GIL,
so concurrent Python threads (e.g. dataloader prefetch) can run. This measures
that on a real Lustre plate: a background "canary" thread spins a counter; we
compare its rate while the main thread is idle vs. during a cold native
scattered read (which assembles partial decoders across many shards). The
fraction (during/idle) is the GIL availability to other Python threads during
the read. BEFORE (assembly outside py.detach): the GIL is held through the cold
index reads -> low. AFTER (assembly inside): released -> high.
"""

from __future__ import annotations

import argparse
import importlib.metadata as im
import threading
import time

import numpy as np
import zarr

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})


def _canary():
    counter = [0]
    stop = [False]

    def spin():
        while not stop[0]:
            counter[0] += 1

    t = threading.Thread(target=spin, daemon=True)
    return counter, stop, t


def _rate(counter, seconds):
    counter[0] = 0
    time.sleep(seconds)
    return counter[0] / seconds


def main() -> None:
    import zarrs

    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True, help="anndata zarr with CSR X (a tahoe plate)")
    p.add_argument("--n-rows", type=int, default=2048)
    p.add_argument("--max-threads", type=int, default=6)
    args = p.parse_args()
    zarr.config.set({"threading.max_workers": args.max_threads})

    print(f"[gil] zarrs={im.version('zarrs')} file={zarrs.__file__}")
    g = zarr.open_group(args.store, mode="r")["X"]
    data = g["data"]
    indptr = g["indptr"][...]
    rows = np.sort(np.random.default_rng(0).choice(len(indptr) - 1, args.n_rows, replace=False))
    gather = np.concatenate([np.arange(indptr[r], indptr[r + 1]) for r in rows]).astype(np.int64)

    counter, stop, t = _canary()
    t.start()
    try:
        idle = _rate(counter, 1.0)  # canary rate with main thread idle (full GIL)
        # COLD read (first touch: assembles partial decoders w/ cold shard-index reads)
        # then WARM repeat (assembly cached -> control: should be ~100% for BOTH builds;
        # only the COLD assembly is where the py.detach move changes GIL availability).
        for label in ("COLD", "WARM"):
            counter[0] = 0
            t0 = time.perf_counter()
            out = data.get_coordinate_selection(gather)
            dt = time.perf_counter() - t0
            during = counter[0] / dt
            avail = 100.0 * during / idle if idle else float("nan")
            print(
                f"[gil] {label} read {dt * 1e3:7.0f} ms ({out.size} elems)  idle={idle:,.0f}/s "
                f"during={during:,.0f}/s  -> GIL avail to other threads = {avail:.0f}%"
            )
    finally:
        stop[0] = True


if __name__ == "__main__":
    main()
