"""Тести генерації датасету та валідації ZIP-архіву (D-1 … D-3, V-1 … V-3)."""
from __future__ import annotations

import io

import pytest
from PIL import Image

import app as app_module

from helpers import (
    CLASS0_NAME,
    CLASS1_NAME,
    SerialPool,
    apply_settings,
    dataset_zip,
    gray_png,
    make_zip,
    read_zip,
    upload,
)

pytestmark = pytest.mark.integration


@pytest.fixture()
def serial_pool(monkeypatch):
    """Прибирає реальний multiprocessing, щоб тест був швидким і стабільним."""
    monkeypatch.setattr(app_module, "Pool", SerialPool)
    yield


def test_d1_dataset_zip_has_pairs_with_class_labels(client, serial_pool):
    apply_settings(client, img_size=50, grid_cells=2, random_seed=123)

    response = client.post("/dataset", json={"total_samples": 5})

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "dataset.zip" in response.headers["content-disposition"]

    files = read_zip(response.content)
    assert len(files) == 10

    class0 = [name for name in files if CLASS0_NAME.match(name)]
    class1 = [name for name in files if CLASS1_NAME.match(name)]
    assert len(class0) == 5
    assert len(class1) == 5

    for content in files.values():
        with Image.open(io.BytesIO(content)) as image:
            assert image.size == (50, 50)
            assert image.format == "PNG"


def test_d2_dataset_size_bounds(client, serial_pool):
    apply_settings(client, img_size=50, grid_cells=2)

    for total_samples in (0, -1, 5001, 10000):
        response = client.post("/dataset", json={"total_samples": total_samples})
        assert response.status_code == 422, (total_samples, response.text)

    response = client.post("/dataset", json={"total_samples": 1})
    assert response.status_code == 200
    assert len(read_zip(response.content)) == 2


def test_d2_dataset_rejects_non_integer_size(client):
    response = client.post("/dataset", json={"total_samples": "багато"})

    assert response.status_code == 422


def test_d3_dataset_generation_is_reproducible_for_same_seed(client, serial_pool):
    apply_settings(client, img_size=50, grid_cells=2, random_seed=321)
    first = read_zip(client.post("/dataset", json={"total_samples": 30}).content)

    apply_settings(client, img_size=50, grid_cells=2, random_seed=321)
    second = read_zip(client.post("/dataset", json={"total_samples": 30}).content)

    assert first == second


def test_d3_different_seed_produces_different_dataset(client, serial_pool):
    apply_settings(client, img_size=50, grid_cells=2, random_seed=1)
    first = read_zip(client.post("/dataset", json={"total_samples": 30}).content)

    apply_settings(client, img_size=50, grid_cells=2, random_seed=2)
    second = read_zip(client.post("/dataset", json={"total_samples": 30}).content)

    assert first != second


def test_v1_valid_archive_returns_image_count(client):
    apply_settings(client, img_size=50, grid_cells=2)
    archive = dataset_zip(img_size=50, class0=3, class1=3)

    response = upload(client, "/dataset/validate", archive, "dataset.zip", "application/zip")

    assert response.status_code == 200
    assert response.json() == {"status": "success", "images": 6, "img_size": 50}


def test_v2_non_zip_file_is_rejected(client):
    response = upload(client, "/dataset/validate", b"plain text", "dataset.txt", "text/plain")

    assert response.status_code == 400
    assert response.json()["detail"] == "Файл не є коректним ZIP-архівом"


def test_v3_wrong_image_size_lists_mismatched_files(client):
    apply_settings(client, img_size=200, grid_cells=10)
    archive = make_zip(
        {
            "bad_300_class0.png": gray_png(300),
            "good_class0.png": gray_png(200),
        }
    )

    response = upload(client, "/dataset/validate", archive, "dataset.zip", "application/zip")

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "1 з 2" in detail
    assert "bad_300_class0.png" in detail
    assert "300×300" in detail
    assert "200×200" in detail
    assert "good_class0.png" not in detail


def test_archive_without_images_is_rejected(client):
    apply_settings(client, img_size=200, grid_cells=10)

    for name, content in (
        ("empty.zip", make_zip({})),
        ("text.zip", make_zip({"readme.txt": b"hello"})),
    ):
        response = upload(client, "/dataset/validate", content, name, "application/zip")
        assert response.status_code == 400
        assert "не знайдено зображень" in response.json()["detail"]


def test_corrupted_image_is_reported(client):
    apply_settings(client, img_size=200, grid_cells=10)
    archive = make_zip({"broken.png": b"definitely not a png"})

    response = upload(client, "/dataset/validate", archive, "dataset.zip", "application/zip")

    assert response.status_code == 400
    assert "пошкоджене зображення" in response.json()["detail"]


def test_validation_reports_only_first_five_mismatches(client):
    apply_settings(client, img_size=200, grid_cells=10)
    files = {f"wrong_{index}.png": gray_png(300) for index in range(7)}
    files["good.png"] = gray_png(200)

    response = upload(client, "/dataset/validate", make_zip(files), "dataset.zip", "application/zip")

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "7 з 8" in detail
    assert "та ще 2" in detail
    assert detail.count("300×300") == 5


def test_validate_uses_current_image_size(client):
    apply_settings(client, img_size=50, grid_cells=2)
    archive = make_zip({"sample_class0.png": gray_png(200)})

    response = upload(client, "/dataset/validate", archive, "dataset.zip", "application/zip")

    assert response.status_code == 400
    assert "200×200" in response.json()["detail"]
    assert "50×50" in response.json()["detail"]
