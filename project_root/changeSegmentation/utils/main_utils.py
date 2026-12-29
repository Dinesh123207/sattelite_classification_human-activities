import base64
from pathlib import Path


def decodeImage(image_base64: str, output_filename: str) -> None:
    """Decode a base64 image string (optionally prefixed with a data URI) to disk."""
    if not image_base64 or not isinstance(image_base64, str):
        raise ValueError("image_base64 must be a non-empty string")
    payload = image_base64.split(",", 1)[1] if image_base64.startswith("data:") and "," in image_base64 else image_base64
    img_data = base64.b64decode(payload, validate=False)
    out_path = Path(output_filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_data)


def encodeImageIntoBase64(image_path: str) -> bytes:
    """Read an image file from disk and return its raw base64-encoded bytes."""
    return base64.b64encode(Path(image_path).read_bytes())
