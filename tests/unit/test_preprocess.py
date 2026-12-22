import io

import numpy as np
import pytest
from PIL import Image

from app.preprocess import MAX_BYTES, InvalidImage, load_image, to_tensor


def encode(size=(300, 200), fmt="JPEG", mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, fmt)
    return buffer.getvalue()


def test_tensor_shape_and_type():
    tensor = to_tensor(load_image(encode()))
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_transparent_png_becomes_rgb():
    assert load_image(encode(fmt="PNG", mode="RGBA")).mode == "RGB"


@pytest.mark.parametrize(
    "data, status",
    [
        (b"", 400),
        (b"not an image", 415),
        (encode(fmt="GIF"), 415),
        (encode(size=(10, 10)), 422),
        (b"0" * (MAX_BYTES + 1), 413),
        (encode()[:200], 415),
    ],
    ids=["empty", "text", "gif", "too-small", "too-big", "truncated"],
)
def test_invalid_inputs(data, status):
    with pytest.raises(InvalidImage) as error:
        load_image(data)
    assert error.value.status == status
