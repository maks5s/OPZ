"""Тести аналізу зображення та прогнозу (A-1 … A-6)."""
from __future__ import annotations

import base64

import numpy as np
import pytest

import app as app_module

from helpers import (
    analyze,
    decode_png,
    defective_png,
    gray_png,
    install_model,
    prepare_template,
    rgb_png,
    template_png,
    wait_for_log,
)

pytestmark = pytest.mark.integration


def test_a1_analysis_requires_template(client):
    response = analyze(client, gray_png(200))

    assert response.status_code == 400
    assert response.json()["detail"] == "Спочатку згенеруйте еталонне зображення"


def test_a2_wrong_image_size_is_reported(client):
    prepare_template(client)

    response = analyze(client, gray_png(300))

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "300×300" in detail
    assert "200×200" in detail


def test_a3_non_image_file_is_rejected(client):
    prepare_template(client)

    response = analyze(client, b"plain text", "input.txt")

    assert response.status_code == 400
    assert response.json()["detail"] == "Не вдалося прочитати вхідне зображення"


def test_empty_upload_is_rejected(client):
    prepare_template(client)

    response = analyze(client, b"")

    assert response.status_code == 400
    assert response.json()["detail"] == "Вхідне зображення порожнє"


def test_a4_without_model_returns_difference_grid_only(client):
    prepare_template(client)

    response = analyze(client, template_png(200))

    assert response.status_code == 200
    body = response.json()
    assert body["grid_cells"] == 10
    assert body["img_size"] == 200
    assert body["prediction"] is None
    assert body["model_ready"] is False
    assert body["prediction_message"] == (
        "Модель ще не навчена — показано лише різницеву сітку"
    )

    difference = decode_png(base64.b64decode(body["difference_grid"]))
    source = decode_png(base64.b64decode(body["source_with_grid"]))
    assert difference.shape == (200, 200, 3)
    assert source.shape == (200, 200, 3)

    # Еталон проти самого себе: усі клітинки нейтральні, є лінії сітки.
    neutral = np.array([242, 243, 239], dtype=np.uint8)
    grid_color = app_module.GRID_COLOR
    assert np.array_equal(difference[5, 5], neutral)
    assert np.array_equal(difference[20, 20], grid_color)
    assert np.any(np.all(source == grid_color, axis=-1))


def test_a5_clean_image_is_classified_as_no_defect(client):
    prepare_template(client)
    install_model(probability=0.05)

    response = analyze(client, template_png(200))

    assert response.status_code == 200
    body = response.json()
    prediction = body["prediction"]
    assert body["model_ready"] is True
    assert body["prediction_message"] is None
    assert prediction["has_defect"] is False
    assert prediction["label"] == "clean"
    assert prediction["label_uk"] == "Без дефекту"
    assert prediction["probability"] == pytest.approx(0.05)
    assert prediction["confidence"] == pytest.approx(0.95)
    assert prediction["threshold"] == 0.5


def test_a6_image_with_defect_is_classified_as_defect(client):
    prepare_template(client)
    install_model(probability=0.95)

    response = analyze(client, defective_png(200))

    assert response.status_code == 200
    body = response.json()
    prediction = body["prediction"]
    assert body["model_ready"] is True
    assert prediction["has_defect"] is True
    assert prediction["label"] == "defect"
    assert prediction["label_uk"] == "Дефект"
    assert prediction["probability"] >= prediction["threshold"]


def test_probability_equal_to_threshold_is_treated_as_defect(client):
    prepare_template(client)
    install_model(probability=0.5)

    response = analyze(client, template_png(200))

    assert response.status_code == 200
    prediction = response.json()["prediction"]
    assert prediction["probability"] == 0.5
    assert prediction["has_defect"] is True
    assert prediction["label"] == "defect"


def test_stale_model_is_not_used_for_prediction(client):
    prepare_template(client, img_size=200, grid_cells=10)
    install_model(grid_cells=20)

    response = analyze(client, template_png(200))

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] is None
    assert body["model_ready"] is False
    assert "потрібно повторне навчання" in body["prediction_message"]


def test_model_inference_error_is_reported(client):
    prepare_template(client)
    install_model(error=RuntimeError("boom"))

    response = analyze(client, template_png(200))

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] is None
    assert body["model_ready"] is False
    assert body["prediction_message"] == "Не вдалося отримати прогноз моделі"

    logs = wait_for_log("analysis_prediction_error")
    assert any("boom" in message["text"] for message in logs)


def test_analysis_respects_minimal_settings(client):
    prepare_template(client, img_size=50, grid_cells=2)

    response = analyze(client, gray_png(50))

    assert response.status_code == 200
    body = response.json()
    assert body["grid_cells"] == 2
    assert body["img_size"] == 50
    assert decode_png(base64.b64decode(body["difference_grid"])).shape == (50, 50, 3)
    assert decode_png(base64.b64decode(body["source_with_grid"])).shape == (50, 50, 3)


def test_rgb_image_is_converted_to_grayscale(client):
    prepare_template(client)
    install_model(probability=0.9)

    response = analyze(client, rgb_png(200), "photo.png")

    assert response.status_code == 200
    assert response.json()["prediction"]["label"] == "defect"


def test_analysis_logs_timing_and_result(client):
    prepare_template(client)
    install_model(probability=0.9)

    analyze(client, defective_png(200))

    logs = wait_for_log("analysis_complete")
    complete = [message for message in logs if message["type"] == "analysis_complete"]
    assert complete
    assert "Модель: дефект" in complete[0]["text"]

    timing = [message for message in logs if message["type"] == "analysis_timing"]
    assert timing
