"""Тести генерації та отримання еталона (T-1, T-2)."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from helpers import apply_settings, decode_png, prepare_template

pytestmark = pytest.mark.integration


def test_t1_template_generation_returns_black_circle_png(client):
    apply_settings(client, img_size=200, grid_cells=10)

    response = client.post("/template")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"].startswith("no-store")

    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == (200, 200)
        assert image.mode == "L"

    array = decode_png(response.content)
    assert array[100, 100] == 0
    assert array[0, 0] == 255
    assert array[0, -1] == 255
    assert array[-1, 0] == 255
    assert array[-1, -1] == 255
    assert set(np.unique(array).tolist()) == {0, 255}


def test_template_respects_current_image_size(client):
    apply_settings(client, img_size=100, grid_cells=10)

    response = client.post("/template")

    assert response.status_code == 200
    array = decode_png(response.content)
    assert array.shape == (100, 100)
    assert array[50, 50] == 0
    assert array[0, 0] == 255


def test_generated_template_is_available_via_get(client):
    generated = client.post("/template").content

    response = client.get("/template")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == generated


def test_t2_template_is_not_available_after_settings_change(client):
    prepare_template(client)

    apply_settings(client, img_size=300, grid_cells=10)

    response = client.get("/template")

    assert response.status_code == 404
    assert response.json()["detail"] == "Еталонне зображення ще не згенеровано"


def test_template_is_not_available_on_fresh_application(client):
    response = client.get("/template")

    assert response.status_code == 404
