"""Модульні тести генерації датасету та рендерингу сіток."""
from __future__ import annotations

import numpy as np
import pytest

import app as app_module
from image_features import compute_grid_intensities, get_template

from helpers import (
    CLASS0_NAME,
    CLASS1_NAME,
    SerialPool,
    decode_png,
)

pytestmark = pytest.mark.unit

SETTINGS = {"img_size": 50, "grid_cells": 2, "random_seed": 123}


def test_pair_worker_returns_clean_and_defective_pair():
    pair = app_module.generate_pair_worker((3, 3, 4, 50, 2, 11))

    assert len(pair) == 2
    (clean_name, clean_bytes, clean_features, clean_label) = pair[0]
    (defect_name, defect_bytes, defect_features, defect_label) = pair[1]

    assert clean_name == "00003_class0_bg3_def0.png"
    assert defect_name == "00003_class1_bg3_def4.png"
    assert CLASS0_NAME.match(clean_name)
    assert CLASS1_NAME.match(defect_name)
    assert clean_label == 0
    assert defect_label == 1

    assert len(clean_features) == 2 * 2
    assert len(defect_features) == 2 * 2
    assert all(-255.0 <= value <= 255.0 for value in clean_features)
    assert all(-255.0 <= value <= 255.0 for value in defect_features)
    assert defect_features != clean_features

    for content in (clean_bytes, defect_bytes):
        array = decode_png(content)
        assert array.shape == (50, 50)
        assert array.dtype == np.uint8


def test_pair_worker_is_reproducible_for_same_seed():
    first = app_module.generate_pair_worker((5, 3, 4, 50, 2, 7))
    second = app_module.generate_pair_worker((5, 3, 4, 50, 2, 7))

    assert [entry[0] for entry in first] == [entry[0] for entry in second]
    assert [entry[1] for entry in first] == [entry[1] for entry in second]
    assert [entry[2] for entry in first] == [entry[2] for entry in second]


def test_pair_worker_depends_on_seed():
    first = app_module.generate_pair_worker((5, 5, 5, 50, 2, 7))
    second = app_module.generate_pair_worker((5, 5, 5, 50, 2, 8))

    # Режими 5/5 малюють випадкові плями, тому різні seed → різні зображення.
    assert first[1][1] != second[1][1]


def test_generate_dataset_builds_requested_pairs(monkeypatch):
    monkeypatch.setattr(app_module, "Pool", SerialPool)
    progress: list[tuple[int, int]] = []

    results = app_module.generate_dataset(
        total_samples=7,
        settings=dict(SETTINGS),
        on_progress=lambda current, total: progress.append((current, total)),
    )

    assert len(results) == 7
    images = [image for pair in results for image in pair]
    assert len(images) == 14
    assert all(len(pair) == 2 for pair in results)

    ids = [int(pair[0][0].split("_")[0]) for pair in results]
    assert ids == sorted(ids)
    assert len(set(ids)) == 7

    for pair in results:
        clean_id = int(pair[0][0].split("_")[0])
        defect_id = int(pair[1][0].split("_")[0])
        assert clean_id == defect_id
        assert pair[0][3] == 0
        assert pair[1][3] == 1

    assert progress == [(index, 7) for index in range(1, 8)]


def test_generate_single_pair_dataset(monkeypatch):
    monkeypatch.setattr(app_module, "Pool", SerialPool)

    results = app_module.generate_dataset(1, dict(SETTINGS))

    assert len(results) == 1
    assert results[0][0][0].endswith("_class0_bg0_def0.png")
    assert results[0][1][0].endswith("_class1_bg0_def3.png")


def test_compute_grid_features_matches_shared_implementation():
    """Дублікат обчислення ознак в app.py має збігатися з image_features."""
    template = get_template(200)
    sample = np.random.default_rng(0).integers(0, 256, (200, 200), dtype=np.uint8)

    app_features = np.asarray(
        app_module.compute_grid_features(template, sample, 200, 10),
        dtype=np.float32,
    )
    shared_features = compute_grid_intensities(template, sample, 10)

    assert np.allclose(app_features, shared_features, atol=1e-5)


def test_render_difference_grid_uses_neutral_color_for_zero_features():
    intensities = np.zeros(100, dtype=np.float32)

    image = decode_png(app_module.render_difference_grid(intensities, 10, 200))

    neutral = np.array([242, 243, 239], dtype=np.uint8)
    grid_color = app_module.GRID_COLOR

    assert image.shape == (200, 200, 3)
    assert np.array_equal(image[5, 5], neutral)
    assert np.array_equal(image[20, 20], grid_color)  # лінія сітки
    assert np.array_equal(image[0, 0], grid_color)


def test_render_difference_grid_colors_positive_and_negative_cells():
    intensities = np.zeros(100, dtype=np.float32)
    intensities[55] = 1.0   # клітинка (5,5) — максимум додатний
    intensities[66] = -1.0  # клітинка (6,6) — максимум від'ємний

    image = decode_png(app_module.render_difference_grid(intensities, 10, 200))

    assert np.array_equal(image[105, 105], np.array([184, 62, 49], dtype=np.uint8))
    assert np.array_equal(image[125, 125], np.array([47, 91, 154], dtype=np.uint8))


def test_render_difference_grid_scales_cells_by_max_abs_value():
    intensities = np.zeros(100, dtype=np.float32)
    intensities[0] = 2.0
    intensities[1] = 1.0

    image = decode_png(app_module.render_difference_grid(intensities, 10, 200))

    neutral = np.array([242, 243, 239], dtype=np.float32)
    positive = np.array([184, 62, 49], dtype=np.float32)

    assert np.array_equal(image[5, 5], positive.astype(np.uint8))
    # Клітинка 1 має половину насиченості клітинки 0.
    expected = (neutral + (positive - neutral) * 0.5).astype(np.uint8)
    assert np.allclose(image[5, 25], expected, atol=1)


def test_render_source_with_grid_draws_grid_lines():
    source = np.full((50, 50, 3), 128, dtype=np.uint8)

    image = decode_png(app_module.render_source_with_grid(source, 2))

    grid_color = app_module.GRID_COLOR
    assert image.shape == (50, 50, 3)
    assert np.array_equal(image[0, 10], grid_color)
    assert np.array_equal(image[25, 10], grid_color)
    assert np.array_equal(image[49, 10], grid_color)  # остання лінія обрізана до краю
    assert np.array_equal(image[10, 10], np.array([128, 128, 128], dtype=np.uint8))
    assert np.array_equal(source, np.full((50, 50, 3), 128, dtype=np.uint8))
