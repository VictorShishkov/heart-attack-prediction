import pandas as pd
import io
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse
import joblib
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import logging
import os

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = FastAPI()

# Загрузка моделей и параметров
try:
    lgb_model = joblib.load('models/lightgbm_model.joblib')
    cb_model = CatBoostClassifier()
    cb_model.load_model('models/catboost_model.cbm')
    xgb_model = xgb.Booster()
    xgb_model.load_model('models/xgboost_model.json')
    scaler = joblib.load('models/scaler.joblib')
    weights = joblib.load('models/weights.joblib')
except Exception as e:
    logger.error(f"Ошибка загрузки моделей: {e}")

model_features = [
    'Age', 'Cholesterol', 'Heart rate', 'Diabetes', 'Family History', 'Smoking',
    'Obesity', 'Alcohol Consumption', 'Exercise Hours Per Week', 'Diet',
    'Previous Heart Problems', 'Medication Use', 'Stress Level',
    'Sedentary Hours Per Day', 'Income', 'BMI', 'Triglycerides',
    'Physical Activity Days Per Week', 'Sleep Hours Per Day', 'Blood sugar',
    'CK-MB', 'Troponin', 'Gender', 'Systolic blood pressure',
    'Diastolic blood pressure', 'Systolic_Diastolic_Ratio',
    'Age_Family_Interaction', 'Cholesterol_Age_Interaction'
]

numeric_cols = [
    'Age', 'Cholesterol', 'Heart rate', 'Exercise Hours Per Week', 'Stress Level',
    'Sedentary Hours Per Day', 'Income', 'BMI', 'Triglycerides',
    'Physical Activity Days Per Week', 'Sleep Hours Per Day', 'Blood sugar',
    'CK-MB', 'Troponin', 'Systolic blood pressure', 'Diastolic blood pressure',
    'Systolic_Diastolic_Ratio', 'Age_Family_Interaction', 'Cholesterol_Age_Interaction'
]

# Глобальная переменная для хранения пути
current_file_path = "E:\\master1\\test_data.csv"

@app.get("/", response_class=HTMLResponse)
async def read_form():
    html_content = """
    <html>
    <head><title>Heart Attack Prediction</title></head>
    <body>
        <h2>Heart Attack Prediction</h2>
        <p>Текущий путь к файлу: <span id="filePath">E:\\master1\\test_data.csv</span></p>
        <form id="changePathForm" action="/change_path" method="post">
            <label for="newPath">Изменить путь к файлу:</label><br>
            <input type="text" id="newPath" name="newPath" value="E:\\master1\\test_data.csv"><br><br>
            <button type="submit">Сохранить путь</button>
        </form>
        <button id="submitBtn">Submit</button>
        <div id="result">
            <h3>История предсказаний:</h3>
        </div>
        <script>
            document.getElementById('submitBtn').addEventListener('click', async () => {
                const response = await fetch('/predict', {
                    method: 'POST'
                });
                const data = await response.json();
                const resultDiv = document.getElementById('result');
                const timestamp = new Date().toLocaleString();
                const newPrediction = document.createElement('p');
                newPrediction.innerText = `${timestamp}: Predictions: ${data.predictions.join(', ')}`;
                resultDiv.appendChild(newPrediction);
            });

            document.getElementById('changePathForm').addEventListener('submit', async (e) => {
                e.preventDefault();
                const newPath = document.getElementById('newPath').value;
                const response = await fetch('/change_path', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/x-www-form-urlencoded'},
                    body: 'newPath=' + encodeURIComponent(newPath)
                });
                const result = await response.json();
                document.getElementById('filePath').innerText = result.path;
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/change_path")
async def change_path(newPath: str = Form(...)):
    global current_file_path
    if os.path.exists(newPath):
        current_file_path = newPath
        logger.debug(f"Путь обновлён на: {current_file_path}")
        return {"status": "success", "path": current_file_path}
    else:
        raise HTTPException(status_code=400, detail=f"Файл по пути {newPath} не найден.")

@app.post("/predict")
async def predict_heart_risk():
    global current_file_path
    try:
        if not os.path.exists(current_file_path):
            raise HTTPException(status_code=400, detail=f"Файл {current_file_path} не найден.")
        data_to_predict = pd.read_csv(current_file_path)
        logger.debug(f"Загруженные данные: колонки {data_to_predict.columns.tolist()}")
        # Добавление недостающих колонок с нулями
        for col in model_features:
            if col not in data_to_predict.columns:
                data_to_predict[col] = 0
        data_to_predict = data_to_predict.reindex(columns=model_features, fill_value=0)
        logger.debug(f"Данные после реиндексации: колонки {data_to_predict.columns.tolist()}")
        # Масштабирование (только для числовых колонок)
        if numeric_cols and all(col in data_to_predict.columns for col in numeric_cols):
            data_to_predict[numeric_cols] = scaler.transform(data_to_predict[numeric_cols])
        else:
            logger.warning("Не все числовые колонки найдены для масштабирования")
        # Предсказания
        lgb_pred = lgb_model.predict(data_to_predict)
        cb_pred = cb_model.predict_proba(data_to_predict)[:, 1]
        xgb_pred = xgb_model.predict(xgb.DMatrix(data_to_predict))
        ensemble_pred = (0.3 * lgb_pred + 0.4 * cb_pred + 0.3 * xgb_pred)
        prediction_binary = (ensemble_pred > 0.35).astype(int)
        logger.debug(f"Предсказания: {prediction_binary.tolist()}")
        return {"predictions": prediction_binary.tolist()}
    except Exception as e:
        logger.error(f"Ошибка обработки: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ошибка обработки: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)

