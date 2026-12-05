import io
from PIL import Image


SYNTHETIC_NORMAL_TEXT = (
    "Sunny afternoon walk in the park followed by coffee and reading a good novel."
)

SYNTHETIC_DISTRESS_TEXT = (
    "I feel overwhelmed, anxious, and exhausted today and cannot focus on my work."
)


def make_dummy_jpeg_bytes(width=16, height=16, color=(120, 140, 160)):
    """Generate a non-sensitive in-memory synthetic JPEG image for automated tests."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf
