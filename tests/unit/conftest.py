import base64
import io

import pytest
from PIL import Image


def _make_png(width: int = 8, height: int = 8, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (width, height), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def make_png():
    return _make_png


@pytest.fixture
def png() -> bytes:
    return _make_png()


@pytest.fixture
def png_b64(png: bytes) -> str:
    return base64.b64encode(png).decode()
