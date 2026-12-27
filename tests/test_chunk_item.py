import pytest

from zarrs._internal import ChunkItem


def test_chunk_shape_overflow():
    one = [slice(0, 1)] * 2
    with pytest.raises(IndexError, match="chunk size overflow"):
        ChunkItem("a", one, (2**32, 2**32), one, (1, 1))
