"""Модульні тести моделі: архітектура, метрики, експорт/імпорт (U-4, U-5)."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from model_trainer import (
    MODEL_FILENAME,
    METADATA_FILENAME,
    METRICS_FILENAME,
    _classification_metrics,
    _round,
    build_model,
    configure_seed,
    export_model_bundle,
    find_optimal_threshold,
    load_model_bundle,
    predict_sample,
    train_defect_model,
)

from helpers import make_zip, read_zip

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# U-4: валідація архітектури
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hidden_layers": 2}, "hidden_layers"),
        ({"hidden_layers": -1}, "hidden_layers"),
        ({"hidden_units": 0}, "hidden_units"),
        ({"hidden_units": 257}, "hidden_units"),
    ],
)
def test_u4_build_model_rejects_invalid_architecture(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_model(feature_count=100, **kwargs)


@pytest.mark.parametrize(
    ("hidden_layers", "hidden_units"),
    [(0, 1), (0, 256), (1, 1), (1, 256)],
)
def test_build_model_accepts_boundary_values(hidden_layers, hidden_units):
    model = build_model(
        feature_count=4,
        hidden_layers=hidden_layers,
        hidden_units=hidden_units,
    )

    assert tuple(model.input_shape) == (None, 4)
    assert tuple(model.output_shape) == (None, 1)


def test_u5_export_and_import_bundle_preserves_predictions():
    rng = np.random.default_rng(1)
    features = np.vstack(
        [
            rng.normal(-0.6, 0.05, (8, 4)),
            rng.normal(0.6, 0.05, (8, 4)),
        ]
    ).astype(np.float32)
    labels = np.array([0] * 8 + [1] * 8)

    model, metrics = train_defect_model(
        features,
        labels,
        epochs=5,
        learning_rate=0.01,
        hidden_layers=0,
        hidden_units=8,
        random_state=1,
    )

    metadata = {
        "format_version": 1,
        "framework": "tensorflow",
        "img_size": 200,
        "grid_cells": 2,
        "feature_count": 4,
        "threshold": 0.5,
    }
    bundle = export_model_bundle(model, metadata, metrics)
    loaded_model, loaded_metadata, loaded_metrics = load_model_bundle(bundle)

    assert loaded_metadata == metadata
    assert loaded_metrics["test_accuracy"] == metrics["test_accuracy"]
    assert loaded_metrics["feature_count"] == metrics["feature_count"]

    for sample in features[:5]:
        original = predict_sample(model, sample)
        restored = predict_sample(loaded_model, sample)
        assert 0.0 <= restored <= 1.0
        assert restored == pytest.approx(original, abs=1e-6)

    assert predict_sample(loaded_model, features[0]) < predict_sample(loaded_model, features[-1])


def test_export_bundle_contains_required_files():
    model = build_model(feature_count=4, hidden_layers=0)
    model.get_layer("normalization").adapt(
        np.random.default_rng(0).random((10, 4)).astype(np.float32)
    )

    bundle = export_model_bundle(
        model,
        {"format_version": 1, "img_size": 50, "grid_cells": 2, "feature_count": 4},
        {"test_accuracy": 90.0},
    )
    files = read_zip(bundle)

    assert set(files) == {MODEL_FILENAME, METADATA_FILENAME, METRICS_FILENAME}
    assert json.loads(files[METADATA_FILENAME])["grid_cells"] == 2
    assert json.loads(files[METRICS_FILENAME])["test_accuracy"] == 90.0


def test_load_bundle_rejects_non_zip():
    with pytest.raises(ValueError, match="ZIP"):
        load_model_bundle(b"this is not a zip archive")


def test_load_bundle_lists_missing_files():
    bundle = make_zip(
        {
            METADATA_FILENAME: json.dumps({"format_version": 1}).encode(),
        }
    )

    with pytest.raises(ValueError) as error:
        load_model_bundle(bundle)

    message = str(error.value)
    assert MODEL_FILENAME in message
    assert METRICS_FILENAME in message


def test_load_bundle_rejects_broken_json():
    bundle = make_zip(
        {
            MODEL_FILENAME: b"model-bytes",
            METADATA_FILENAME: b"{not json",
            METRICS_FILENAME: b"{}",
        }
    )

    with pytest.raises(ValueError, match="некоректний JSON"):
        load_model_bundle(bundle)


@pytest.mark.parametrize("payload", [b"[]", b"42", b'"text"'])
def test_load_bundle_requires_json_objects(payload):
    bundle = make_zip(
        {
            MODEL_FILENAME: b"model-bytes",
            METADATA_FILENAME: payload,
            METRICS_FILENAME: b"{}",
        }
    )

    with pytest.raises(ValueError, match="JSON-об'єкт"):
        load_model_bundle(bundle)


def test_load_bundle_wraps_broken_keras_model():
    bundle = make_zip(
        {
            MODEL_FILENAME: b"not-a-keras-model",
            METADATA_FILENAME: b"{}",
            METRICS_FILENAME: b"{}",
        }
    )

    with pytest.raises(ValueError, match="Keras-модель"):
        load_model_bundle(bundle)


# ---------------------------------------------------------------------------
# Метрики та допоміжна логіка
# ---------------------------------------------------------------------------
def test_classification_metrics_for_perfect_separation():
    metrics = _classification_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.9, 0.8]),
        threshold=0.5,
    )

    assert metrics["accuracy"] == 100.0
    assert metrics["balanced_accuracy"] == 100.0
    assert metrics["precision"] == 100.0
    assert metrics["recall"] == 100.0
    assert metrics["f1"] == 100.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["per_class"]["class0"]["support"] == 2
    assert metrics["per_class"]["class1"]["support"] == 2


def test_classification_metrics_handles_no_positive_predictions():
    metrics = _classification_metrics(
        np.array([0, 1, 1, 0]),
        np.array([0.1, 0.2, 0.3, 0.4]),
        threshold=0.5,
    )

    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["balanced_accuracy"] == 50.0
    assert metrics["confusion_matrix"] == [[2, 0], [2, 0]]


def test_classification_metrics_threshold_is_inclusive():
    metrics = _classification_metrics(
        np.array([0, 1]),
        np.array([0.49, 0.5]),
        threshold=0.5,
    )

    assert metrics["accuracy"] == 100.0


def test_round_handles_none_and_rounds():
    assert _round(None) is None
    assert _round(0.123456) == 0.1235
    assert _round(1.5, digits=0) == 2.0


def test_find_optimal_threshold_stays_within_bounds():
    threshold = find_optimal_threshold(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
    )

    assert 0.05 <= threshold <= 0.95


def test_find_optimal_threshold_clips_extreme_values():
    threshold = find_optimal_threshold(np.array([0, 1]), np.array([0.0, 1.0]))

    assert threshold == 0.95


@pytest.mark.parametrize("method", ["youden", "f1"])
def test_find_optimal_threshold_supports_both_methods(method):
    threshold = find_optimal_threshold(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
        method=method,
    )

    assert 0.05 <= threshold <= 0.95


def test_configure_seed_makes_generation_repeatable():
    configure_seed(123)
    first = (random.random(), np.random.rand())
    configure_seed(123)
    second = (random.random(), np.random.rand())

    assert first == second
