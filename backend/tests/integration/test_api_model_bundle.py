"""Тести експорту та імпорту моделі (E-1 … E-6)."""
from __future__ import annotations

import json

import numpy as np
import pytest

import app as app_module
from model_trainer import (
    MODEL_FILENAME,
    METADATA_FILENAME,
    METRICS_FILENAME,
    build_model,
    export_model_bundle,
    predict_sample,
)

from helpers import (
    apply_settings,
    install_model,
    load_bundle,
    make_zip,
    model_metadata,
    read_zip,
    set_state_model,
)

pytestmark = pytest.mark.integration

BUNDLE_FILES = {MODEL_FILENAME, METADATA_FILENAME, METRICS_FILENAME}


@pytest.fixture(scope="module")
def model_100():
    model = build_model(feature_count=100, hidden_layers=1, hidden_units=8)
    model.get_layer("normalization").adapt(
        np.random.default_rng(0).random((32, 100)).astype(np.float32)
    )
    return model


def make_bundle(model, metadata: dict, metrics: dict | None = None) -> bytes:
    return export_model_bundle(
        model,
        metadata,
        metrics if metrics is not None else {"test_accuracy": 90.0},
    )


def features_vector() -> np.ndarray:
    return np.linspace(-2.0, 2.0, 100, dtype=np.float32)


def test_e1_export_without_model_returns_404(client):
    response = client.get("/model/download")

    assert response.status_code == 404
    assert response.json()["detail"] == "Модель ще не навчена або не завантажена"


def test_e2_exported_bundle_contains_model_metadata_and_metrics(client, model_100):
    apply_settings(client, img_size=200, grid_cells=10)
    metadata = model_metadata(200, 10, hidden_units=8, architecture="dense_8_relu")
    metrics = {"test_accuracy": 91.5, "train_accuracy": 97.0, "test_f1": 90.0}
    set_state_model(model_100, metadata, metrics)

    response = client.get("/model/download")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "defect-model.zip" in response.headers["content-disposition"]

    files = read_zip(response.content)
    assert set(files) == BUNDLE_FILES
    assert json.loads(files[METADATA_FILENAME]) == metadata
    assert json.loads(files[METRICS_FILENAME]) == metrics


def test_e2_imported_bundle_restores_predictions(client, model_100):
    apply_settings(client, img_size=200, grid_cells=10)
    metadata = model_metadata(200, 10, hidden_units=8)
    metrics = {"test_accuracy": 91.5}
    bundle = make_bundle(model_100, metadata, metrics)

    features = features_vector()
    expected_probability = predict_sample(model_100, features)

    set_state_model(model_100, metadata, metrics)
    downloaded = client.get("/model/download").content
    set_state_model(None, None, None)

    response = load_bundle(client, downloaded)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["model"]["source"] == "loaded"
    assert body["model"]["img_size"] == 200
    assert body["model"]["grid_cells"] == 10
    assert body["metrics"] == metrics

    assert app_module.app.state.model_metrics == metrics
    restored_probability = predict_sample(app_module.app.state.model, features)
    assert restored_probability == pytest.approx(expected_probability, abs=1e-6)

    status = client.get("/model/status").json()
    assert status["ready"] is True
    assert status["status"] == "ready"


def test_e3_import_rejects_non_zip_file(client):
    response = load_bundle(client, b"plain text", "model.txt")

    assert response.status_code == 400
    assert "Файл не є коректним ZIP-архівом" in response.json()["detail"]


def test_e4_incomplete_bundle_lists_missing_files(client, model_100):
    apply_settings(client, img_size=200, grid_cells=10)
    metadata = model_metadata(200, 10)
    complete = read_zip(make_bundle(model_100, metadata))
    incomplete = make_zip(
        {name: content for name, content in complete.items() if name != METRICS_FILENAME}
    )

    response = load_bundle(client, incomplete)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert METRICS_FILENAME in detail
    assert "відсутні обов'язкові файли" in detail
    assert app_module.app.state.model is None


def test_e5_incompatible_model_reports_both_configurations(client, model_100):
    apply_settings(client, img_size=200, grid_cells=20)
    metadata = model_metadata(200, 10)  # модель для сітки 10×10
    bundle = make_bundle(model_100, metadata)

    response = load_bundle(client, bundle)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Модель несумісна з поточними налаштуваннями" in detail
    assert "grid_cells=10" in detail
    assert "grid_cells=20" in detail
    assert "100 ознак" in detail
    assert "400 ознак" in detail
    assert app_module.app.state.model is None


def test_e6_unsupported_format_version_is_rejected(client, model_100):
    apply_settings(client, img_size=200, grid_cells=10)
    metadata = model_metadata(200, 10, format_version=2)

    response = load_bundle(client, make_bundle(model_100, metadata))

    assert response.status_code == 400
    assert "Непідтримувана версія формату моделі" in response.json()["detail"]


def test_unsupported_framework_is_rejected(client, model_100):
    apply_settings(client, img_size=200, grid_cells=10)
    metadata = model_metadata(200, 10, framework="pytorch")

    response = load_bundle(client, make_bundle(model_100, metadata))

    assert response.status_code == 400
    assert "непідтримуваний фреймворк" in response.json()["detail"]


def test_model_with_unexpected_input_shape_is_rejected(client):
    apply_settings(client, img_size=200, grid_cells=10)
    wrong_model = build_model(feature_count=400, hidden_layers=0)
    wrong_model.get_layer("normalization").adapt(
        np.random.default_rng(1).random((8, 400)).astype(np.float32)
    )
    metadata = model_metadata(200, 10)  # metadata обіцяє 100 ознак

    response = load_bundle(client, make_bundle(wrong_model, metadata))

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "неочікувану форму" in detail
    assert "(None, 400)" in detail
    assert "(None, 100)" in detail


def test_import_rejects_empty_file(client):
    response = load_bundle(client, b"")

    assert response.status_code == 400
    assert response.json()["detail"] == "Файл моделі порожній"


def test_import_conflicts_with_running_training(client, model_100, monkeypatch):
    apply_settings(client, img_size=200, grid_cells=10)
    monkeypatch.setattr(app_module.app.state, "model_training", True)
    bundle = make_bundle(model_100, model_metadata(200, 10))

    response = load_bundle(client, bundle)

    assert response.status_code == 409
    assert response.json()["detail"] == "Навчання моделі вже виконується"


def test_failed_import_keeps_previously_loaded_model(client, model_100):
    apply_settings(client, img_size=200, grid_cells=10)
    install_model(probability=0.7)
    previous_model = app_module.app.state.model
    assert previous_model is not None

    incompatible = make_bundle(model_100, model_metadata(200, 20))
    response = load_bundle(client, incompatible)

    assert response.status_code == 400
    assert app_module.app.state.model is previous_model
    assert client.get("/model/status").json()["status"] == "ready"
