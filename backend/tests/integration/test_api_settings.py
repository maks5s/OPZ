"""Тести налаштувань системи та скидання стану (S-1 … S-5)."""
from __future__ import annotations

import pytest

import app as app_module

from helpers import apply_settings, install_model, prepare_template, wait_for_log

pytestmark = pytest.mark.integration

DEFAULT_SETTINGS = {"random_seed": 47, "img_size": 200, "grid_cells": 10}


def test_settings_default_values(client):
    response = client.get("/settings")

    assert response.status_code == 200
    assert response.json() == DEFAULT_SETTINGS


def test_s1_valid_settings_are_saved_and_template_is_reset(client):
    prepare_template(client)

    response = apply_settings(client, img_size=200, grid_cells=10, random_seed=42)

    assert response.json()["status"] == "success"
    assert response.json()["current_settings"] == {
        "random_seed": 42,
        "img_size": 200,
        "grid_cells": 10,
    }
    assert client.get("/settings").json() == {
        "random_seed": 42,
        "img_size": 200,
        "grid_cells": 10,
    }
    assert client.get("/template").status_code == 404


def test_unchanged_settings_keep_existing_template(client):
    first = prepare_template(client)

    apply_settings(client, img_size=200, grid_cells=10, random_seed=47)

    second = client.get("/template")
    assert second.status_code == 200
    assert second.content == first


@pytest.mark.parametrize(
    ("payload", "detail_fragment"),
    [
        ({"img_size": 200, "grid_cells": 30}, "має націло ділитися"),
        ({"img_size": 50, "grid_cells": 3, "random_seed": 1}, "має націло ділитися"),
    ],
)
def test_s2_image_size_must_be_divisible_by_grid(client, payload, detail_fragment):
    response = client.post("/settings", json=payload)

    assert response.status_code == 400
    assert detail_fragment in response.json()["detail"]
    # Невдала валідація не змінює поточні налаштування.
    assert client.get("/settings").json()["grid_cells"] == 10


def test_s3_lower_bounds(client):
    apply_settings(client, img_size=50, grid_cells=2)

    assert client.get("/settings").json()["img_size"] == 50
    assert client.get("/settings").json()["grid_cells"] == 2

    apply_settings(client, img_size=49, grid_cells=2, expected_status=422)
    assert client.get("/settings").json()["img_size"] == 50


def test_s4_upper_bounds(client):
    apply_settings(client, img_size=1000, grid_cells=50)
    assert client.get("/settings").json()["img_size"] == 1000
    assert client.get("/settings").json()["grid_cells"] == 50

    apply_settings(client, img_size=1001, grid_cells=50, expected_status=422)
    apply_settings(client, img_size=1000, grid_cells=51, expected_status=422)
    apply_settings(client, img_size=2000, grid_cells=2, expected_status=422)

    settings = client.get("/settings").json()
    assert settings["img_size"] == 1000
    assert settings["grid_cells"] == 50


@pytest.mark.parametrize("grid_cells", [1, 51])
def test_grid_cells_bounds_are_validated(client, grid_cells):
    apply_settings(client, img_size=1000, grid_cells=grid_cells, expected_status=422)


def test_s5_changing_grid_clears_trained_model_and_logs_reason(client):
    prepare_template(client)
    install_model(probability=0.9)

    status = client.get("/model/status").json()
    assert status["status"] == "ready"
    assert status["ready"] is True

    apply_settings(client, img_size=200, grid_cells=20)

    status = client.get("/model/status").json()
    assert status["status"] == "not_ready"
    assert status["ready"] is False
    assert status["model"] is None
    assert app_module.app.state.template is None

    logs = wait_for_log("model_invalidated")
    assert any(
        "Налаштування зображення або сітки змінено" in message["text"]
        for message in logs
    )


def test_s5_changing_image_size_clears_model(client):
    prepare_template(client)
    install_model()

    apply_settings(client, img_size=300, grid_cells=10)

    assert client.get("/model/status").json()["status"] == "not_ready"


def test_seed_only_change_keeps_model_but_resets_template(client):
    prepare_template(client)
    install_model()

    apply_settings(client, img_size=200, grid_cells=10, random_seed=99)

    assert client.get("/model/status").json()["status"] == "ready"
    assert client.get("/template").status_code == 404


def test_model_learned_for_other_settings_is_reported_as_stale(client):
    prepare_template(client, img_size=200, grid_cells=10)
    install_model(grid_cells=20)

    status = client.get("/model/status").json()

    assert status["ready"] is False
    assert status["status"] == "stale"
    assert "інших налаштувань" in status["message"]


def test_training_settings_defaults_and_update(client):
    defaults = client.get("/training-settings").json()
    assert defaults == {
        "epochs": 200,
        "learning_rate": 0.001,
        "hidden_layers": 1,
        "hidden_units": 16,
    }

    response = client.post(
        "/training-settings",
        json={"epochs": 5, "learning_rate": 0.01, "hidden_layers": 0, "hidden_units": 1},
    )

    assert response.status_code == 200
    assert response.json()["current_settings"] == {
        "epochs": 5,
        "learning_rate": 0.01,
        "hidden_layers": 0,
        "hidden_units": 1,
    }
    assert client.get("/training-settings").json()["epochs"] == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"epochs": 0, "learning_rate": 0.001, "hidden_layers": 1, "hidden_units": 16},
        {"epochs": 1, "learning_rate": 0, "hidden_layers": 1, "hidden_units": 16},
        {"epochs": 1, "learning_rate": -0.01, "hidden_layers": 1, "hidden_units": 16},
        {"epochs": 1, "learning_rate": 0.001, "hidden_layers": 2, "hidden_units": 16},
        {"epochs": 1, "learning_rate": 0.001, "hidden_layers": 1, "hidden_units": 0},
        {"epochs": 1, "learning_rate": 0.001, "hidden_layers": 1, "hidden_units": 257},
    ],
)
def test_training_settings_reject_invalid_hyperparameters(client, payload):
    response = client.post("/training-settings", json=payload)

    assert response.status_code == 422
    # Некоректні значення не зберігаються.
    assert client.get("/training-settings").json()["epochs"] == 200


def test_training_settings_accept_boundaries(client):
    for payload in (
        {"epochs": 1, "learning_rate": 1e-6, "hidden_layers": 0, "hidden_units": 1},
        {"epochs": 1, "learning_rate": 0.001, "hidden_layers": 1, "hidden_units": 256},
    ):
        assert client.post("/training-settings", json=payload).status_code == 200
