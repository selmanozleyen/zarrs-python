import numpy as np
import pytest
import zarr
from zarr.api.asynchronous import create_array
from zarr.core.buffer.cpu import NDBuffer


@pytest.mark.parametrize("as_list_subclass", [False, True])
@pytest.mark.parametrize("last", [4, 5], ids=["contiguous", "fallback"])
async def test_one_shot_read_batch(tmp_path, last, as_list_subclass):
    from zarr.core.array_spec import ArraySpec, parse_array_config
    from zarr.core.buffer import default_buffer_prototype

    data = np.arange(6 * 2, dtype="i4").reshape(6, 2)
    with zarr.config.set({"codec_pipeline.strict": last == 4}):
        a = await create_array(tmp_path, data=data, chunks=data.shape, compressors=None)
    spec = ArraySpec(
        shape=data.shape,
        dtype=a.metadata.dtype,
        fill_value=a.metadata.fill_value,
        config=parse_array_config(None),
        prototype=default_buffer_prototype(),
    )
    key = a.store_path / a.metadata.encode_chunk_key((0, 0))

    def projection(rows, start):
        source = (np.array(rows), slice(None))
        target = (slice(start, start + len(rows)), slice(None))
        return key, spec, source, target, False

    items = iter([projection([1, 2], 0), projection([3, last], 2)])

    # A list subclass can override iteration and yield its items only once.
    class Batch(list):
        def __iter__(self):
            return items

    out = np.full((4, 2), -1, dtype="i4")
    batch = Batch() if as_list_subclass else items
    await a.codec_pipeline.read(batch, NDBuffer.from_numpy_array(out))
    np.testing.assert_array_equal(out, data[[1, 2, 3, last]])
