"""Testing/benchmark helpers for the zarrs codec pipeline.

Importable from anywhere that depends on ``zarrs`` (e.g. the bench harness here and
cf-train's ``myapp-loadbench``), so the fallback-detection logic lives in exactly
one place instead of being copy-pasted per call site.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator


@contextlib.contextmanager
def count_fallbacks(*, writes: bool = False) -> Iterator[list[int]]:
    """Count python-zarr fallbacks inside the block.

    Every fallback out of the zarrs Rust pipeline goes through
    :class:`zarr.core.codec_pipeline.BatchedCodecPipeline`. Patching its ``read``
    (and, when ``writes=True``, ``write``) and counting calls proves whether a
    given operation was served natively (count 0) or fell back.

    Yields a single-element list ``[n]`` whose ``[0]`` is the total number of
    fallbacks (reads plus, if enabled, writes) observed.
    """
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    counter = [0]
    orig_read = BatchedCodecPipeline.read
    orig_write = BatchedCodecPipeline.write

    async def counting_read(self, *args, **kwargs):
        counter[0] += 1
        return await orig_read(self, *args, **kwargs)

    async def counting_write(self, *args, **kwargs):
        counter[0] += 1
        return await orig_write(self, *args, **kwargs)

    BatchedCodecPipeline.read = counting_read
    if writes:
        BatchedCodecPipeline.write = counting_write
    try:
        yield counter
    finally:
        BatchedCodecPipeline.read = orig_read
        if writes:
            BatchedCodecPipeline.write = orig_write
