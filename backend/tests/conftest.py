"""Спільні налаштування pytest для тестів бекенду.

Тести запускаються з каталогу ``backend`` (``python -m pytest``).
Каталог backend додається до ``sys.path``, щоб імпортувати ``app``,
``image_features`` та ``model_trainer`` так само, як це робить uvicorn.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_DIR.parent
for path in (BACKEND_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402


@pytest.fixture()
def client():
    """Свіжий екземпляр застосунку на кожен тест (lifespan виконано).

    Кожен тест отримує чистий стан: налаштування за замовчуванням,
    відсутні еталон і модель.
    """
    with TestClient(app_module.app) as test_client:
        yield test_client
