# Автоматизовані тести бекенду

Набір pytest-тестів для серверної частини (FastAPI + TensorFlow/Keras).
Фронтенд та наскрізні (E2E) сценарії залишаються для ручної перевірки — тут
їх навмисно немає.

## Встановлення та запуск

Потрібен **Python 3.12** (як у `backend/Dockerfile` і `backend/.venv`).
Для 3.13+ немає wheel `tensorflow_cpu==2.21.0`, тому встановлення
`requirements.txt` там завершиться помилкою.

```bash
cd backend

# 1. Залежності застосунку (пропустіть, якщо .venv уже готовий)
python -m pip install -r requirements.txt

# 2. Лише тестові інструменти
python -m pip install -r requirements-dev.txt

python -m pytest                 # весь набір (~15 с, 126 тестів)
python -m pytest -m unit         # лише модульні тести
python -m pytest -m integration  # лише інтеграційні (TestClient)
python -m pytest -m "not slow"   # без реального навчання TensorFlow
python -m pytest tests/unit      # те саме, але за каталогом
python -m pytest tests/integration
```

Окремі файли/тести:

```bash
python -m pytest tests/integration/test_api_settings.py
python -m pytest tests/integration/test_api_training.py -k tr4
```

Запускати з каталогу `backend`: `conftest.py` додає його до `sys.path`, тому
окремий сервер (uvicorn) не потрібен — `TestClient` сам виконує `lifespan`.

## Принципи

- `client` (фікстура в `conftest.py`) створює **чистий стан застосунку** на
  кожен тест: налаштування за замовчуванням, без еталона й моделі.
- Модульні тести (`-m unit`) не використовують `TestClient`: перевіряються
  чисті функції `image_features`, `model_trainer` та генерації датасету.
- Інтеграційні тести (`-m integration`) проходять HTTP-шар через
  `fastapi.testclient.TestClient`.
- Важке навчання Keras у швидких тестах підміняється двійником
  (`helpers.install_fake_trainer`), але ознаки, валідація архіву, метадані та
  зміна стану перевіряються справжнім кодом ендпоінта.
- Один тест із реальним TensorFlow позначений `slow`
  (`tests/integration/test_real_training.py`): повний ланцюжок «еталон → датасет →
  навчання → аналіз → експорт → імпорт».
- `multiprocessing.Pool` у тестах генерації замінюється на послідовний
  `SerialPool`, щоб уникнути повільних і крихких дочірніх процесів на Windows.

## Відповідність тестовим сценаріям (tests.md)

| ID зі стратегії | Файл | Що перевіряється |
|---|---|---|
| U-1 | `unit/test_image_features.py` | еталон 200×200 uint8, круг r=70, фон 255 |
| U-2 | `unit/test_image_features.py` | однакові зображення → нульовий вектор grid² |
| U-3 | `unit/test_image_features.py` | один піксель → −255/площа клітинки (−0.64 для 10×10) |
| U-4 | `unit/test_model_trainer.py` | `hidden_layers`/`hidden_units` поза межами → `ValueError` |
| U-5 | `unit/test_model_trainer.py` | експорт → імпорт зберігає прогнози |
| S-1 … S-5 | `integration/test_api_settings.py` | валідація меж, подільність, скидання еталона/моделі, логи |
| T-1, T-2 | `integration/test_api_template.py` | PNG еталона; 404 після зміни налаштувань |
| D-1 … D-3 | `unit/test_dataset_generation.py`, `integration/test_api_dataset.py` | склад ZIP, межі 1/5000, відтворюваність за seed |
| V-1 … V-3 | `integration/test_api_dataset.py` | кількість зображень, не-ZIP, невідповідний розмір |
| TR-1 … TR-7 | `integration/test_api_training.py` | передумови, 409, гіперпараметри, пропуск файлів без мітки |
| M-1 | `integration/test_api_training.py` | статус `not_ready` до навчання, `ready`/`stale` після |
| A-1 … A-6 | `integration/test_api_analyze.py` | відсутній еталон/модель, розмір, формат, прогноз clean/defect |
| E-1 … E-6 | `integration/test_api_model_bundle.py` | 404 без моделі, склад бандла, несумісність, версія формату |
| E2E, інтерфейс | — | ручна перевірка (автоматизація не передбачена) |

Додатково покриті граничні/негативні випадки, яких немає в таблиці стратегії:
порожні файли, пошкоджені PNG, понад 5 невідповідностей у ZIP, зміна
налаштувань під час навчання (409), виняток моделі під час прогнозу,
неочікувана форма входу Keras-моделі, непідтримуваний фреймворк бандла.

## Структура

```
backend/
  pytest.ini
  requirements-dev.txt
  tests/
    conftest.py              # фікстура client, sys.path
    helpers.py               # фабрики PNG/ZIP, двійники моделі, логів
    unit/                    # чисті функції без HTTP (~швидкі)
      test_image_features.py   # U-1 … U-3
      test_dataset_generation.py  # генерація пар, рендер сіток
      test_model_trainer.py    # U-4, U-5, метрики, поріг, seed
    integration/             # HTTP-шар через TestClient
      test_api_settings.py     # S-1 … S-5
      test_api_template.py     # T-1, T-2
      test_api_dataset.py      # D-1 … D-3, V-1 … V-3
      test_api_training.py     # TR-1 … TR-7, M-1
      test_api_analyze.py      # A-1 … A-6
      test_api_model_bundle.py # E-1 … E-6
      test_real_training.py    # повільний тест із реальним TensorFlow
```
