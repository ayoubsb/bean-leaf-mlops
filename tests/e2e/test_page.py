"""Browser test against a running server (E2E_URL)."""
import io
import os

from PIL import Image
from playwright.sync_api import Page, expect

URL = os.getenv("E2E_URL", "http://127.0.0.1:8000")


def upload(page: Page, name: str, data: bytes):
    page.set_input_files("#file", files=[{"name": name, "mimeType": "image/jpeg", "buffer": data}])
    page.click("#submit")


def test_invalid_then_valid_upload(page: Page):
    page.goto(URL)
    upload(page, "empty.jpg", b"")
    expect(page.locator("#error")).to_contain_text("empty")

    buffer = io.BytesIO()
    Image.new("RGB", (500, 500), (40, 120, 40)).save(buffer, "JPEG")
    upload(page, "leaf.jpg", buffer.getvalue())
    expect(page.locator("#result")).to_be_visible()
    expect(page.locator("#version")).to_contain_text("Model version")
