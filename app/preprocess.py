"""Image validation and preprocessing, shared by training and serving."""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 5 * 1024 * 1024
MIN_SIDE = 64
MAX_PIXELS = 25_000_000
SIZE = 224
ALLOWED_FORMATS = {"JPEG", "PNG"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class InvalidImage(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def load_image(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImage(400, "The file is empty. Choose a JPEG or PNG photo of a bean leaf.")
    if len(data) > MAX_BYTES:
        raise InvalidImage(413, "The file is larger than 5 MB. Resize or compress the photo.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_FORMATS:
            raise InvalidImage(415, "Unsupported format. Upload a JPEG or PNG photo.")
        width, height = image.size
        if min(width, height) < MIN_SIDE:
            raise InvalidImage(422, f"The image is too small. Use at least {MIN_SIDE}x{MIN_SIDE} pixels.")
        if width * height > MAX_PIXELS:
            raise InvalidImage(413, "The image has too many pixels. Resize it below 25 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImage(415, "This is not a readable image. Upload a JPEG or PNG photo.") from error


def to_tensor(image: Image.Image) -> np.ndarray:
    """Return a float32 array of shape (1, 3, 224, 224)."""
    resized = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    pixels = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    return pixels.transpose(2, 0, 1)[np.newaxis, ...]
