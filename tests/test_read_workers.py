import numpy as np
import pytest
import zarr
from zarr.codecs import ZstdCodec


@pytest.mark.parametrize("name", ["read_workers", "decode_workers"])
def test_worker_count_must_be_positive(tmp_path, name):
    with (
        zarr.config.set({f"codec_pipeline.{name}": 0}),
        pytest.raises(ValueError, match=name),
    ):
        zarr.create_array(tmp_path, shape=(8,), dtype="i4")


@pytest.mark.parametrize(("readers", "decoders"), [(None, 1), (1, 2), (2, 1)])
def test_read_workers(tmp_path, readers, decoders):
    a = zarr.create_array(
        tmp_path, shape=(16,), chunks=(4,), dtype="i4", compressors=[ZstdCodec()]
    )
    a[:12] = np.arange(12)
    with zarr.config.set({
        "codec_pipeline.strict": True,
        "codec_pipeline.read_workers": readers,
        "codec_pipeline.decode_workers": decoders,
    }):
        a = zarr.open_array(tmp_path, mode="r")
    expected = np.r_[np.arange(12), np.zeros(4)]
    np.testing.assert_array_equal(a[:], expected)
    np.testing.assert_array_equal(a[1:-1], expected[1:-1])
    (tmp_path / "c" / "1").write_bytes(b"invalid")
    with pytest.raises(OSError, match="frame"):
        a[:]
