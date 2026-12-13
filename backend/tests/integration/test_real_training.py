"""Повільний інтеграційний тест із реальним навчанням TensorFlow.

Позначений ``slow``: можна вимкнути через ``pytest -m "not slow"``.
Перевіряє повний ланцюжок «еталон → датасет → навчання → аналіз →
експорт → імпорт» без підміни моделі.
"""
from __future__ import annotations

import pytest

from helpers import (
    analyze,
    apply_settings,
    apply_training_settings,
    load_bundle,
    prepare_template,
    real_dataset_zip,
    template_png,
    train,
    wait_for_log,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

IMG_SIZE = 50
GRID_CELLS = 2
EPOCHS = 3


def _train_model(client):
    prepare_template(client, img_size=IMG_SIZE, grid_cells=GRID_CELLS, random_seed=7)
    apply_training_settings(
        client,
        epochs=EPOCHS,
        learning_rate=0.01,
        hidden_layers=0,
        hidden_units=4,
    )

    response = train(client, real_dataset_zip(IMG_SIZE, GRID_CELLS, pairs=6, seed=7))

    assert response.status_code == 200, response.text
    return response.json()


def test_real_training_analysis_export_and_import_roundtrip(client):
    body = _train_model(client)

    metadata = body["model"]
    metrics = body["metrics"]
    assert metadata["feature_count"] == GRID_CELLS * GRID_CELLS
    assert metadata["img_size"] == IMG_SIZE
    assert metadata["grid_cells"] == GRID_CELLS
    assert metadata["source"] == "trained"
    assert 0.0 <= metrics["test_accuracy"] <= 100.0
    assert metrics["feature_count"] == GRID_CELLS * GRID_CELLS

    status = client.get("/model/status").json()
    assert status["ready"] is True
    assert status["status"] == "ready"

    logs = wait_for_log("model_training_complete")
    assert any(
        message["type"] == "model_training_progress"
        and f"Епоха {EPOCHS}/{EPOCHS}" in message["text"]
        for message in logs
    )

    first = analyze(client, template_png(IMG_SIZE))
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert first_body["prediction"] is not None
    assert first_body["model_ready"] is True
    assert 0.0 <= first_body["prediction"]["probability"] <= 1.0
    assert first_body["prediction"]["label"] in {"defect", "clean"}

    bundle = client.get("/model/download")
    assert bundle.status_code == 200

    imported = load_bundle(client, bundle.content)
    assert imported.status_code == 200, imported.text
    assert imported.json()["model"]["source"] == "loaded"

    second = analyze(client, template_png(IMG_SIZE))
    assert second.status_code == 200
    second_body = second.json()
    assert second_body["prediction"] is not None
    assert second_body["prediction"]["probability"] == pytest.approx(
        first_body["prediction"]["probability"], abs=1e-6
    )
    assert second_body["prediction"]["label"] == first_body["prediction"]["label"]
