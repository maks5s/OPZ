"""Фабрики тестових даних і дрібні утиліти для тестів бекенду.

Модуль навмисно не містить тестів: pytest не збирає файли без префікса
``test_``.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from typing import Iterable, Optional

import numpy as np
from PIL import Image

import app as app_module
from image_features import get_template

# Іменування файлів, яке генерує застосунок (D-1).
CLASS0_NAME = re.compile(r"^\d{5}_class0_bg\d+_def0\.png$")
CLASS1_NAME = re.compile(r"^\d{5}_class1_bg\d+_def\d+\.png$")

DEFAULT_TRAINING_SETTINGS = {
    "epochs": 200,
    "learning_rate": 0.001,
    "hidden_layers": 1,
    "hidden_units": 16,
}


# ---------------------------------------------------------------------------
# Зображення та ZIP-архіви
# ---------------------------------------------------------------------------
def encode_png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def gray_png(size: int = 200, value: int = 255) -> bytes:
    return encode_png(np.full((size, size), value, dtype=np.uint8))


def rgb_png(size: int = 200, value: int = 128) -> bytes:
    return encode_png(np.full((size, size, 3), value, dtype=np.uint8))


def template_png(size: int = 200) -> bytes:
    """PNG еталона (чорний круг на білому фоні)."""
    return encode_png(get_template(size))


def defective_png(size: int = 200, block: int = 10) -> bytes:
    """Еталон із помітним дефектом (біла ділянка в центрі круга)."""
    array = get_template(size).copy()
    start = size // 2 - block // 2
    array[start:start + block, start:start + block] = 255
    return encode_png(array)


def decode_png(contents: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(contents)) as image:
        return np.asarray(image)


def make_zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def read_zip(contents: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def dataset_zip(
    img_size: int = 200,
    class0: int = 6,
    class1: int = 6,
    unlabeled: int = 0,
    extra_files: Optional[dict[str, bytes]] = None,
) -> bytes:
    """ZIP із зображеннями потрібного розміру та мітками в іменах."""
    files: dict[str, bytes] = {}
    for index in range(class0):
        files[f"sample_{index:03d}_class0.png"] = gray_png(img_size)
    for index in range(class1):
        files[f"sample_{index:03d}_class1.png"] = defective_png(img_size)
    for index in range(unlabeled):
        files[f"sample_{index:03d}_nolabel.png"] = gray_png(img_size)
    if extra_files:
        files.update(extra_files)
    return make_zip(files)


def real_dataset_zip(
    img_size: int = 50,
    grid_cells: int = 2,
    pairs: int = 6,
    seed: int = 7,
) -> bytes:
    """ZIP із реальних пар «чистий/дефектний», згенерованих застосунком."""
    files: dict[str, bytes] = {}
    for sample_id in range(pairs):
        for filename, content, _, _ in app_module.generate_pair_worker(
            (sample_id, 3, 4, img_size, grid_cells, seed)
        ):
            files[filename] = content
    return make_zip(files)


# ---------------------------------------------------------------------------
# HTTP-помічники
# ---------------------------------------------------------------------------
def apply_settings(
    client,
    *,
    img_size: int = 200,
    grid_cells: int = 10,
    random_seed: Optional[int] = 47,
    expected_status: int = 200,
):
    response = client.post(
        "/settings",
        json={
            "img_size": img_size,
            "grid_cells": grid_cells,
            "random_seed": random_seed,
        },
    )
    assert response.status_code == expected_status, response.text
    return response


def apply_training_settings(client, *, expected_status: int = 200, **overrides):
    payload = {**DEFAULT_TRAINING_SETTINGS, **overrides}
    response = client.post("/training-settings", json=payload)
    assert response.status_code == expected_status, response.text
    return response


def prepare_template(
    client,
    *,
    img_size: int = 200,
    grid_cells: int = 10,
    random_seed: Optional[int] = 47,
) -> bytes:
    """Застосовує налаштування та генерує еталон."""
    apply_settings(
        client,
        img_size=img_size,
        grid_cells=grid_cells,
        random_seed=random_seed,
    )
    response = client.post("/template")
    assert response.status_code == 200, response.text
    return response.content


def upload(client, path: str, contents: bytes, filename: str, content_type: str = "application/octet-stream"):
    return client.post(path, files={"file": (filename, contents, content_type)})


def analyze(client, contents: bytes, filename: str = "sample.png"):
    return upload(client, "/analyze", contents, filename, "image/png")


def train(client, archive: bytes, filename: str = "dataset.zip"):
    return upload(client, "/model/train", archive, filename, "application/zip")


def load_bundle(client, archive: bytes, filename: str = "model.zip"):
    return upload(client, "/model/load", archive, filename, "application/zip")


# ---------------------------------------------------------------------------
# Стан застосунку
# ---------------------------------------------------------------------------
def model_metadata(img_size: int, grid_cells: int, **overrides) -> dict:
    metadata = {
        "format_version": 1,
        "framework": "tensorflow",
        "architecture": "stub",
        "img_size": int(img_size),
        "grid_cells": int(grid_cells),
        "feature_count": int(grid_cells) ** 2,
        "hidden_layers": 0,
        "hidden_units": 4,
        "threshold": 0.5,
        "epochs": 1,
        "source": "trained",
    }
    metadata.update(overrides)
    return metadata


def set_state_model(model, metadata: dict, metrics: Optional[dict] = None) -> None:
    app_module.app.state.model = model
    app_module.app.state.model_metadata = metadata
    app_module.app.state.model_metrics = metrics if metrics is not None else {}


class FakeModel:
    """Мінімальний двійник Keras-моделі для швидких тестів ендпоінтів."""

    def __init__(self, probability: float = 0.5, error: Optional[Exception] = None):
        self.probability = float(probability)
        self.error = error
        self.calls = 0

    def predict(self, x, verbose: int = 0):
        if self.error is not None:
            raise self.error
        x = np.asarray(x)
        self.calls += 1
        return np.full((x.shape[0], 1), self.probability, dtype=np.float32)


def install_model(
    *,
    probability: float = 0.5,
    img_size: Optional[int] = None,
    grid_cells: Optional[int] = None,
    threshold: float = 0.5,
    error: Optional[Exception] = None,
):
    """Кладе у стан застосунку «готову» модель з коректними метаданими."""
    settings = app_module.app.state.settings
    size = int(settings["img_size"] if img_size is None else img_size)
    cells = int(settings["grid_cells"] if grid_cells is None else grid_cells)
    metadata = model_metadata(size, cells, threshold=threshold)
    model = FakeModel(probability, error=error)
    set_state_model(
        model,
        metadata,
        {"train_accuracy": 99.0, "test_accuracy": 95.0, "threshold": threshold},
    )
    return model, metadata


def install_fake_trainer(
    monkeypatch,
    *,
    probability: float = 0.5,
    metrics: Optional[dict] = None,
    on_train=None,
) -> dict:
    """Підміняє ``model_trainer.train_defect_model`` швидким двійником.

    Ендпоінт ``/model/train`` імпортує функцію всередині виклику, тому
    підміна атрибута модуля працює без зміни коду застосунку.
    """
    import model_trainer

    calls: dict = {}
    default_metrics = {
        "train_accuracy": 100.0,
        "test_accuracy": 95.0,
        "test_precision": 95.0,
        "test_recall": 95.0,
        "test_f1": 95.0,
        "test_roc_auc": 0.99,
        "threshold": 0.5,
    }

    def fake_train(X, y, **kwargs):
        calls["X"] = np.asarray(X, dtype=np.float32)
        calls["y"] = np.asarray(y).reshape(-1)
        calls["kwargs"] = dict(kwargs)

        progress_callback = kwargs.get("progress_callback")
        epochs = int(kwargs.get("epochs", 1))
        if progress_callback is not None:
            progress_callback(1, 100.0, 50.0)
            progress_callback(epochs, 100.0, 95.0)

        if on_train is not None:
            on_train()

        return FakeModel(probability), dict(default_metrics if metrics is None else metrics)

    monkeypatch.setattr(model_trainer, "train_defect_model", fake_train)
    return calls


class SerialPool:
    """Послідовна заміна ``multiprocessing.Pool`` для тестів.

    Дозволяє перевіряти логіку ``generate_dataset`` без породження
    процесів (на Windows це повільно й крихко всередині pytest).
    """

    def __init__(self, processes=None):
        self.processes = processes

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def imap_unordered(self, func, iterable: Iterable):
        for item in iterable:
            yield func(item)


# ---------------------------------------------------------------------------
# Черга логів (SSE)
# ---------------------------------------------------------------------------
def drain_logs(timeout: float = 2.0, min_count: int = 1) -> list[dict]:
    queue = app_module.app.state.log_queue
    collected: list[dict] = []
    deadline = time.monotonic() + timeout

    while True:
        while not queue.empty():
            collected.append(queue.get_nowait())
        if len(collected) >= min_count or time.monotonic() >= deadline:
            return collected
        time.sleep(0.005)


def wait_for_log(message_type: str, timeout: float = 2.0) -> list[dict]:
    """Чекає, поки в черзі з'явиться повідомлення потрібного типу."""
    queue = app_module.app.state.log_queue
    collected: list[dict] = []
    deadline = time.monotonic() + timeout

    while True:
        while not queue.empty():
            collected.append(queue.get_nowait())
        if any(message.get("type") == message_type for message in collected):
            return collected
        if time.monotonic() >= deadline:
            return collected
        time.sleep(0.005)
