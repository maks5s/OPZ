"""Модульні тести побудови еталона й різницевих ознак (U-1 … U-3)."""
from __future__ import annotations

import numpy as np
import pytest

from image_features import compute_grid_intensities, get_template, make_masks

pytestmark = pytest.mark.unit


def test_u1_template_shape_values_and_radius():
    """U-1: еталон 200×200 uint8, круг радіуса 70, фон 255."""
    size = 200
    template = get_template(size)

    assert template.shape == (size, size)
    assert template.dtype == np.uint8
    assert set(np.unique(template).tolist()) == {0, 255}

    # Центр — чорний, рівно на межі круга — ще чорний, одразу за нею — білий.
    assert template[100, 100] == 0
    assert template[100, 100 + 70] == 0
    assert template[100, 100 + 71] == 255
    assert template[100 + 70, 100] == 0
    assert template[100 + 71, 100] == 255

    for corner in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert template[corner] == 255


def test_masks_partition_image_and_report_center_and_radius():
    circle_mask, background_mask, center, radius = make_masks(200)

    assert center == (100, 100)
    assert radius == 70
    assert circle_mask.shape == (200, 200)
    assert background_mask.shape == (200, 200)
    assert not np.any(circle_mask & background_mask)
    assert np.all(circle_mask | background_mask)
    assert int(circle_mask.sum()) == int((get_template(200) == 0).sum())


def test_u2_identical_images_have_all_zero_features():
    """U-2: однакові зображення дають нульовий вектор довжини grid²."""
    template = get_template(200)

    features = compute_grid_intensities(template, template.copy(), 10)

    assert features.shape == (100,)
    assert features.dtype == np.float32
    assert np.allclose(features, 0.0)


@pytest.mark.parametrize("grid_cells", [2, 10, 20])
def test_u3_single_defect_pixel_value(grid_cells):
    """U-3: один білий піксель круга дає ознаку −255/площу_клітинки."""
    size = 200
    template = get_template(size)
    sample = template.copy()
    sample[100, 100] = 255

    features = compute_grid_intensities(template, sample, grid_cells)

    cell_size = size // grid_cells
    expected_index = (100 // cell_size) * grid_cells + (100 // cell_size)
    expected_value = -255.0 / (cell_size * cell_size)

    assert features.shape == (grid_cells * grid_cells,)
    nonzero = np.flatnonzero(features)
    assert nonzero.tolist() == [expected_index]
    assert features[expected_index] == pytest.approx(expected_value, rel=1e-6)
    # Для сітки 10×10 це −0.6375 ≈ −0.64, як у тестовій документації.
    if grid_cells == 10:
        assert features[expected_index] == pytest.approx(-0.6375, abs=1e-6)


def test_background_defect_has_positive_sign():
    """Дефект на фоні (білий → чорний) дає додатну різницю."""
    template = get_template(200)
    sample = template.copy()
    sample[0, 0] = 0

    features = compute_grid_intensities(template, sample, 10)

    assert int(np.count_nonzero(features)) == 1
    assert features[0] == pytest.approx(255.0 / 400.0, rel=1e-6)


def test_features_do_not_modify_inputs():
    template = get_template(50)
    sample = template.copy()
    sample[25, 25] = 128
    template_before = template.copy()
    sample_before = sample.copy()

    compute_grid_intensities(template, sample, 2)

    assert np.array_equal(template, template_before)
    assert np.array_equal(sample, sample_before)
