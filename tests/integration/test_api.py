"""API with the real model: run the training commands first."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def leaf():
    buffer = io.BytesIO()
    Image.new("RGB", (500, 500), (40, 120, 40)).save(buffer, "JPEG")
    return buffer.getvalue()


def post(client, data):
    return client.post("/predict", files={"file": ("leaf.jpg", data, "image/jpeg")})


def test_health_and_page(client):
    assert client.get("/health").status_code == 200
    assert "Bean leaf check" in client.get("/").text


def test_prediction_matches_model_card(client):
    body = post(client, leaf()).json()
    card = client.get("/model-card").json()
    assert body["label"] in card["classes"]
    assert body["model_version"] == card["model_version"]


def test_invalid_then_valid_request(client):
    assert post(client, b"").status_code == 400
    assert client.post("/predict").status_code == 422
    assert post(client, leaf()).status_code == 200
