from __future__ import annotations

import numpy as np
import pytest
import zarr
from zarr.core.buffer.cpu import NDBuffer


def test_read_batch_iterator(tmp_path, monkeypatch):
    data = np.arange(16, dtype=np.int32)
    a = zarr.create_array(tmp_path, data=data, chunks=(4,))
    pipeline = type(a._async_array.codec_pipeline)
    read = pipeline.read

    async def read_once(self, batch_info, *args, **kwargs):
        await read(self, iter(batch_info), *args, **kwargs)

    monkeypatch.setattr(pipeline, "read", read_once)
    np.testing.assert_array_equal(a[1:12], data[1:12])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_read_output_conversion(tmp_path, dtype):
    data = np.arange(16, dtype=np.int32)
    a = zarr.create_array(tmp_path, data=data, chunks=(4,))
    target = np.empty(10, dtype=dtype)
    a.get_orthogonal_selection(slice(1, 11), out=NDBuffer(target))
    np.testing.assert_array_equal(target, data[1:11].astype(dtype))
