import numpy as np
import pytest
import zarr
from zarr.api.asynchronous import open_array
from zarr.codecs import GzipCodec, ZstdCodec
from zarr.core.array_spec import ArraySpec, parse_array_config
from zarr.core.buffer import default_buffer_prototype
from zarr.core.buffer.cpu import NDBuffer


@pytest.mark.parametrize("codec", [ZstdCodec(), GzipCodec()])
@pytest.mark.parametrize("starts", [(3, 0, 3, 8), (1, 7, 9, 2), (3, 0, 7, 9, 10)])
@pytest.mark.parametrize("workers", [None, 1])
async def test_partial_shard_slices_keep_output_order(tmp_path, starts, codec, workers):
    values = np.arange(16 * 8, dtype="i4").reshape(16, 8)
    array = zarr.create_array(
        tmp_path,
        shape=values.shape,
        dtype=values.dtype,
        chunks=(8, 8),
        shards=values.shape,
        compressors=[codec],
    )
    array[:] = values
    with zarr.config.set({
        "codec_pipeline.strict": True,
        "codec_pipeline.read_workers": workers,
        "codec_pipeline.decode_workers": workers,
    }):
        a = await open_array(store=tmp_path, mode="r")
        spec = ArraySpec(
            shape=values.shape,
            dtype=a.metadata.dtype,
            fill_value=a.metadata.fill_value,
            config=parse_array_config(None),
            prototype=default_buffer_prototype(),
        )
        key = a.store_path / a.metadata.encode_chunk_key((0, 0))
        batch = []
        out = np.full((2 * len(starts) + 2, 6), -1, dtype="i4")
        expected = out.copy()
        for i, row in enumerate(starts):
            source = (slice(row, row + 2), slice(1, 5))
            target = (slice(2 * i + 1, 2 * i + 3), slice(1, 5))
            batch.append((key, spec, source, target, False))
            expected[target] = values[source]
        await a.codec_pipeline.read(batch, NDBuffer.from_numpy_array(out))
        np.testing.assert_array_equal(out, expected)
