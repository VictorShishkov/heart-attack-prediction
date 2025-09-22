# Приложение для предсказания риска сердечного приступа

## Описание проекта

Этот репозиторий содержит приложение на базе FastAPI для предсказания риска сердечного приступа с использованием ансамбля моделей машинного обучения (LightGBM, CatBoost и XGBoost). Модели были обучены на датасетах `heart_train.csv` и `heart_test.csv`, с предварительной обработкой данных, включая заполнение пропусков, обработку аномалий, feature engineering и балансировку классов с помощью SMOTENC.

### Основные компоненты:

- **Jupyter Notebook**: `Подготовка моделей.ipynb` — скрипт для обработки данных, обучения моделей и сохранения их в папку `Models`.
- **FastAPI приложение**: `main.py` — сервер API для загрузки данных из CSV-файла и получения предсказаний.
- **Модели и артефакты**: Папка `Models` содержит:
  - `catboost_model.cbm` — модель CatBoost.
  - `lightgbm_model.joblib` — модель LightGBM.
  - `scaler.joblib` — StandardScaler для нормализации.
  - `weights.joblib` — веса для ансамбля.
  - `xgboost_model.json` — модель XGBoost.
  - Дополнительные файлы: `medians.joblib`, `modes.joblib`, `diet_mapping.joblib`, `feature_names.joblib`, `best_thresh.joblib`.

Проект использует ансамбль моделей с весами, основанными на ROC AUC. Предсказания возвращаются в бинарном формате (0/1) на основе порога, оптимизированного по F1-score.

## Требования

- Python 3.8+ (рекомендуется 3.12, как в notebook).
- Библиотеки: `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `lightgbm`, `catboost`, `xgboost`, `joblib`, `fastapi`, `uvicorn`, `shap` (опционально для анализа).

Установите зависимости с помощью файла `requirements.txt`.

## Установка

1. **Клонируйте репозиторий**:

   ```bash
   git clone https://github.com/yourusername/heart-attack-prediction-api.git
   cd heart-attack-prediction-api
   ```

2. **Создайте виртуальное окружение** (рекомендуется):

   ```bash
   python -m venv venv
   # На Windows:
   venv\Scripts\activate
   # На macOS/Linux:
   source venv/bin/activate
   ```

3. **Установите зависимости**: Создайте файл `requirements.txt` в корне репозитория со следующим содержимым:

   ```text
   pandas>=1.5.0
   numpy>=1.24.0
   scikit-learn>=1.3.0
   imbalanced-learn>=0.10.0
   lightgbm>=4.0.0
   catboost>=1.2.0
   xgboost>=1.7.0
   joblib>=1.3.0
   fastapi>=0.100.0
   uvicorn>=0.23.0
   shap>=0.42.0  # Опционально для SHAP-анализа
   ```

   Затем выполните:

   ```bash
   pip install -r requirements.txt
   ```

4. **Подготовьте данные**:

   - Поместите тестовый CSV-файл (например, `test_data.csv`) в нужное место (по умолчанию: `E:\master1\test_data.csv`).
   - Убедитесь, что CSV содержит необходимые столбцы (см. `model_features` в `main.py`). Недостающие столбцы будут заполнены нулями.
   - Для обучения моделей: Поместите `heart_train.csv` и `heart_test.csv` в корень или `/datasets/` и запустите notebook.

## Запуск

### 1. Обучение моделей (опционально, если модели уже сохранены)

- Откройте `Подготовка моделей.ipynb` в Jupyter Notebook:

  ```bash
  jupyter notebook "Подготовка моделей.ipynb"
  ```
- Выполните все ячейки. Это создаст папку `Models` с моделями и артефактами, а также `predictions.csv` с предсказаниями на тестовом датасете.

### 2. Запуск FastAPI сервера

- Убедитесь, что в `main.py` добавлен импорт `uvicorn`:

  ```python
  import uvicorn
  ```
- Запустите сервер:

  ```bash
  python main.py
  ```
- Сервер будет доступен по адресу `http://127.0.0.1:8000`.

### 3. Использование API

- Откройте браузер и перейдите на `http://127.0.0.1:8000`.
- Веб-интерфейс позволяет:
  - Изменить путь к CSV-файлу (по умолчанию: `E:\master1\test_data.csv`).
  - Нажать "Submit" для получения предсказаний.
- Предсказания отображаются в разделе "История предсказаний" (0/1 для каждого ряда в CSV).

#### Эндпоинты API:

- **GET /**: Возвращает HTML-форму для взаимодействия.
- **POST /change_path**: Изменяет путь к CSV-файлу (тело: `newPath=путь_к_файлу`).
- **POST /predict**: Выполняет предсказания на основе текущего CSV. Возвращает JSON: `{"predictions": [0, 1, ...]}`.

#### Пример запроса на предсказание (с помощью curl):

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json"
```

## Структура репозитория

```
heart-attack-prediction-api/
├── README.md                 # Эта инструкция
├── requirements.txt          # Зависимости
├── main.py                   # FastAPI приложение
├── Подготовка моделей.ipynb  # Jupyter notebook для обучения
├── Models/                   # Папка с моделями (добавьте в .gitignore, если не хотите коммитить)
│   ├── catboost_model.cbm
│   ├── lightgbm_model.joblib
│   ├── scaler.joblib
│   ├── weights.joblib
│   ├── xgboost_model.json
│   ├── medians.joblib
│   ├── modes.joblib
│   ├── diet_mapping.joblib
│   ├── feature_names.joblib
│   └── best_thresh.joblib
├── heart_train.csv           # Датасет для обучения (опционально)
├── heart_test.csv            # Датасет для теста (опционально)
├── predictions.csv           # Результаты предсказаний (генерируется)
└── .gitignore                # Игнорировать большие файлы моделей, если нужно
```

## Модели и производительность

- **Обработка данных**:

  - Заполнение пропусков медианами/модами.
  - Преобразование категориальных признаков (Gender: Male=1, Female=0; Diet: factorize).
  - Feature engineering: соотношение систолического/диастолического давления, взаимодействия Age*Family History, Cholesterol*Age.
  - Удаление аномалий (IsolationForest) и дубликатов.
  - Нормализация числовых признаков (StandardScaler).
  - Балансировка классов (SMOTENC).

- **Модели**:

  - **LightGBM**: Параметры с early stopping, F1 \~0.85, AUC \~0.92 (на кросс-валидации).
  - **CatBoost**: Автоматический баланс классов, F1 \~0.84, AUC \~0.91.
  - **XGBoost**: С scale_pos_weight, F1 \~0.83, AUC \~0.90.

- **Ансамбль**:

  - Взвешенный по AUC, порог \~0.35 (оптимизирован по F1).
  - Финальный F1 \~0.86, AUC \~0.93.

- **SHAP-анализ**: В notebook для интерпретации важности признаков (например, Cholesterol, Age).

## Устранение неполадок

- **Ошибки загрузки моделей**: Убедитесь, что все файлы в `Models/` присутствуют и пути корректны.
- **Проблемы с зависимостями**: Если CatBoost/XGBoost не устанавливаются, используйте `conda install catboost` или `conda install xgboost`.
- **Проблемы с путями**: Проверьте пути к файлам (особенно на Windows vs Linux).
- **Данные**: Если в тестовых данных диастолическое давление &lt;=0, возможны NaN; добавьте обработку в код.
- **Кодировка**: Убедитесь, что окружение поддерживает UTF-8 для русских имён файлов.

## Возможные улучшения

- Добавить аутентификацию для API.
- Реализовать загрузку CSV через UploadFile.
- Настроить деплой на Heroku, Render или Docker.
- Добавить тесты с использованием pytest.
- Оптимизировать порог предсказания для конкретных задач.

## Создание репозитория на GitHub

1. **Создайте репозиторий**:

   - Перейдите на GitHub и нажмите "New repository".
   - Название: `heart-attack-prediction-api`.
   - Описание: "Приложение FastAPI для предсказания риска сердечного приступа с использованием ансамбля ML-моделей".
   - Выберите публичный/приватный доступ.
   - Инициализируйте с README (или используйте этот), добавьте .gitignore (Python) и лицензию (MIT).

2. **Загрузите файлы**:

   - Создайте локальную папку проекта.
   - Добавьте файлы: `main.py`, `Подготовка моделей.ipynb`, `requirements.txt`, папку `Models` (или исключите через .gitignore).
   - Инициализируйте Git и запушьте:

     ```bash
     git init
     git add .
     git commit -m "Initial commit: Heart Attack Prediction API"
     git branch -M main
     git remote add origin https://github.com/yourusername/heart-attack-prediction-api.git
     git push -u origin main
     ```
   - Для больших файлов моделей (&gt;100MB) используйте Git LFS:

     ```bash
     git lfs install
     git lfs track "*.joblib" "*.cbm" "*.json"
     git add .gitattributes
     git add .
     git commit -m "Add models with Git LFS"
     git push
     ```

3. **Добавьте README.md**:

   - Скопируйте этот текст в `README.md`.
   - Запушьте: `git add README.md && git commit -m "Add README" && git push`.

4. **Проверьте**:

   - Клонируйте репозиторий заново и проверьте запуск: `python main.py`.

## Контакты

Если у вас есть вопросы или предложения, создайте issue в репозитории или свяжитесь через GitHub.