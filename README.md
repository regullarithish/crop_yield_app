# Crop Yield Predictor website

1. `pip install -r requirements.txt`
2. `python app.py`
3. Open http://127.0.0.1:5000

The first run trains the 4 models (KNN, Linear Regression, SVM, Random Forest) and caches them
in `model_cache.joblib`. Delete that file if you change the dataset or model settings.
