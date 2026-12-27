from __future__ import annotations

import pytest


def test_forked_process_rejects_inherited_readers(tmp_path):
    import os
    import subprocess
    import sys

    if not hasattr(os, "fork"):
        pytest.skip("requires fork")
    # Keep fork and its timeout isolated from pytest and its worker threads.
    code = """
import os, sys
import numpy as np
import zarr
zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
a = zarr.create_array(sys.argv[1], data=np.arange(8), chunks=(8,))
impl = a._async_array.codec_pipeline.impl
out = np.empty(8, dtype=np.int64)
pid = os.fork()
if pid == 0:
    try:
        impl.retrieve_chunks_and_apply_index([], out)
    except RuntimeError as err:
        os._exit(0 if "forked process" in str(err) else 2)
    os._exit(1)
assert os.waitpid(pid, 0)[1] == 0
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=20)
