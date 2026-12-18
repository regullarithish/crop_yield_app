# Crop Yield Predictor

Crop Yield Predictor is a Flask web app that estimates crop yield from location,
soil, weather, and farm-area inputs. It uses a supplied Indian crop dataset to
train four regression models and shows their predictions alongside model
performance and soil-type charts.

## What the app does

- Lets you select a state, district, crop, and soil type.
- Accepts soil pH, nitrogen, phosphorus, potassium, rainfall, temperature,
  humidity, and cultivated area.
- Returns yield estimates from K-Nearest Neighbors (KNN), Linear Regression,
  Support Vector Regression (SVM), and Random Forest.
- Highlights the model with the strongest hold-out score and estimates total
  production for the entered area.
- Displays model evaluation metrics and charts describing soil types in the
  dataset.

## Dataset and model

The training data is `data/indian_crop_yield_soil_rainfall_dataset.csv`. The
target column is `Yield_tonnes_per_ha`; the remaining columns provide the
location, crop, soil, weather, and area inputs.

When the app starts without a usable cache, it cleans text fields, prepares
categorical and numeric features, and trains all four models. Numeric features
are imputed and scaled; categorical features are imputed and one-hot encoded.
The target is log-transformed during training to handle the wide range of
recorded yields. The data is split into training and hold-out sets, and the app
selects the model with the highest hold-out R² on the log scale.

The trained models and evaluation data are saved to `model_cache.joblib` so
they can be reused on later starts. This generated file is excluded from Git.
If you change model settings or replace the dataset, delete the cache before
restarting to train the models again.

## Run locally

Install Python, then open a terminal in the project directory and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. The first
start trains the models and may take longer; later starts use the cache when it
is newer than the dataset.

## Deploy to Vercel

Import the GitHub repository into Vercel and deploy it with the Flask framework
detected from `requirements.txt`. During the Vercel build, the project trains
the models and packages a compressed cache with the function. Requests load
that cache instead of training models during startup. The function also
includes the dataset, templates, and chart images it needs at runtime, and its
maximum duration is set to 300 seconds.

## Prediction API

The website sends a JSON `POST` request to `/predict`. Include all input
columns, using strings for `State`, `District`, `Crop`, and `Soil_Type`, and
numbers for the remaining fields. The response contains each model's
prediction, the selected best model, its yield estimate, estimated total
production for `Area_ha`, and the crop's median yield in the dataset. Invalid
or unknown inputs return an error response with HTTP 400.

## Project files

```text
app.py                                      Flask app and model training
data/indian_crop_yield_soil_rainfall_dataset.csv
                                            Training dataset
templates/index.html                       Web interface
static/images/                             Soil distribution charts
requirements.txt                            Python dependencies
```

## Interpreting results

Predictions are estimates based on the supplied dataset and are not a
substitute for local agronomic advice. The dataset labels its target as
tonnes per hectare, but the recorded values for Coconut, Tea, and Rubber are
much larger than typical tonnes-per-hectare values. The app displays assumed
units for these crops (nuts/ha for Coconut and kg/ha for Tea and Rubber); verify
these units against the original data source before using those predictions
for planning.
