"""Тести навчання моделі та статусу (TR-1 … TR-7, M-1)."""
from __future__ import annotations

import pytest

import app as app_module

from helpers import (
    apply_settings,
    apply_training_settings,
    dataset_zip,
    gray_png,
    install_fake_trainer,
    make_zip,
    prepare_template,
    train,
    wait_for_log,
)

pytestmark = pytest.mark.integration


def _training_ready(client) -> None:
    apply_settings(client, img_size=200, grid_cells=10, random_seed=42)
    client.post("/template")


def test_m1_status_before_training(client):
    status = client.get("/model/status").json()

    assert status["ready"] is False
    assert status["training"] is False
    assert status["status"] == "not_ready"
    assert status["message"] == "Модель ще не навчена"
    assert status["model"] is None
    assert status["progress"] is None
    assert status["settings"] == {"img_size": 200, "grid_cells": 10}


def test_tr1_training_requires_template(client):
    response = train(client, dataset_zip())

    assert response.status_code == 400
    assert response.json()["detail"] == "Спочатку згенеруйте еталонне зображення"
    # Прапорець навчання скидається у finally навіть для помилки.
    assert app_module.app.state.model_training is False


def test_tr2_empty_dataset_file_is_rejected(client):
    _training_ready(client)

    response = train(client, b"")

    assert response.status_code == 400
    assert response.json()["detail"] == "Файл датасету порожній"


def test_tr3_too_few_images_per_class(client):
    _training_ready(client)
    archive = dataset_zip(img_size=200, class0=5, class1=5)

    response = train(client, archive)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "class0 — 5" in detail
    assert "class1 — 5" in detail
    assert "6" in detail
    assert app_module.app.state.model_training is False


def test_tr4_successful_training_saves_model_and_metrics(client, monkeypatch):
    _training_ready(client)
    apply_training_settings(client, epochs=3, hidden_units=4)
    calls = install_fake_trainer(monkeypatch, probability=0.9)

    response = train(client, dataset_zip(img_size=200, class0=6, class1=6))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"

    metadata = body["model"]
    assert metadata["format_version"] == 1
    assert metadata["framework"] == "tensorflow"
    assert metadata["img_size"] == 200
    assert metadata["grid_cells"] == 10
    assert metadata["feature_count"] == 100
    assert metadata["source"] == "trained"
    assert metadata["dataset_filename"] == "dataset.zip"
    assert metadata["epochs"] == 3
    assert metadata["random_state"] == 42

    metrics = body["metrics"]
    assert metrics["feature_count"] == 100
    assert metrics["train_accuracy"] == 100.0
    assert metrics["test_accuracy"] == 95.0

    # Ендпоінт справді обчислив різницеві ознаки для кожного зображення.
    assert calls["X"].shape == (12, 100)
    assert set(calls["y"].tolist()) == {0, 1}
    assert calls["kwargs"]["epochs"] == 3
    assert calls["kwargs"]["hidden_units"] == 4
    assert calls["kwargs"]["learning_rate"] == 0.001
    assert calls["kwargs"]["random_state"] == 42

    status = client.get("/model/status").json()
    assert status["ready"] is True
    assert status["status"] == "ready"
    assert status["training"] is False
    assert status["model"]["feature_count"] == 100
    assert status["metrics"]["test_accuracy"] == 95.0
    assert status["progress"] is None
    assert app_module.app.state.model_training is False

    logs = wait_for_log("model_training_complete")
    assert any(message["type"] == "model_training_complete" for message in logs)


def test_tr5_training_conflict_when_already_running(client, monkeypatch):
    _training_ready(client)
    monkeypatch.setattr(app_module.app.state, "model_training", True)

    response = train(client, dataset_zip())

    assert response.status_code == 409
    assert response.json()["detail"] == "Навчання моделі вже виконується"


@pytest.mark.parametrize(
    "overrides",
    [
        {"epochs": 0},
        {"epochs": -5},
        {"hidden_layers": 2},
        {"hidden_units": 0},
        {"hidden_units": 257},
        {"learning_rate": 0},
    ],
)
def test_tr6_invalid_hyperparameters_are_rejected(client, overrides):
    response = apply_training_settings(client, expected_status=422, **overrides)

    assert response.status_code == 422


def test_tr7_unlabeled_files_are_skipped_with_warning(client, monkeypatch):
    _training_ready(client)
    calls = install_fake_trainer(monkeypatch)
    archive = dataset_zip(img_size=200, class0=6, class1=6, unlabeled=2)

    response = train(client, archive)

    assert response.status_code == 200, response.text
    assert calls["X"].shape == (12, 100)

    logs = wait_for_log("model_training_warning")
    assert any("без мітки class0/class1: 2" in message["text"] for message in logs)


def test_training_rejects_non_zip_archive(client):
    _training_ready(client)

    response = train(client, b"not a zip", "dataset.zip")

    assert response.status_code == 400
    assert response.json()["detail"] == "Файл не є коректним ZIP-архівом"


def test_training_rejects_archive_without_images(client):
    _training_ready(client)

    response = train(client, make_zip({"readme.txt": b"hello"}))

    assert response.status_code == 400
    assert "не знайдено зображень" in response.json()["detail"]


def test_training_rejects_images_of_wrong_size(client):
    _training_ready(client)
    archive = make_zip(
        {
            "a_class0.png": gray_png(300),
            "b_class1.png": gray_png(300),
        }
    )

    response = train(client, archive)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "не відповідають розміру 200×200" in detail
    assert "300×300" in detail


def test_training_aborts_when_settings_change_midway(client, monkeypatch):
    _training_ready(client)

    def change_settings():
        app_module.app.state.settings = {
            **app_module.app.state.settings,
            "grid_cells": 20,
        }

    install_fake_trainer(monkeypatch, on_train=change_settings)

    response = train(client, dataset_zip(img_size=200, class0=6, class1=6))

    assert response.status_code == 409
    assert "змінилися під час навчання" in response.json()["detail"]
    assert app_module.app.state.model is None
    assert app_module.app.state.model_training is False


def test_training_returns_500_when_trainer_fails(client, monkeypatch):
    _training_ready(client)

    def boom():
        raise RuntimeError("boom")

    install_fake_trainer(monkeypatch, on_train=boom)

    response = train(client, dataset_zip(img_size=200, class0=6, class1=6))

    assert response.status_code == 500
    assert "Помилка навчання моделі" in response.json()["detail"]
    assert "boom" in response.json()["detail"]
    assert app_module.app.state.model_training is False
