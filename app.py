"""Crop Yield Prediction website (Flask + scikit-learn).

Run:  pip install -r requirements.txt
      python app.py        ->  open http://127.0.0.1:5000
"""
import os
import tempfile
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "data", "indian_crop_yield_soil_rainfall_dataset.csv")
IS_VERCEL = os.environ.get("VERCEL") == "1"
CACHE = os.path.join(BASE, "model_cache.joblib")
RUNTIME_CACHE = os.path.join(tempfile.gettempdir(), "crop_yield_model_cache.joblib")
TARGET = "Yield_tonnes_per_ha"

# In the dataset these crops have yields in the thousands, so they are clearly
# NOT in tonnes/ha. Units below are an assumption - change if you know better.
UNIT_OVERRIDE = {"Coconut": "nuts/ha", "Tea": "kg/ha", "Rubber": "kg/ha"}


def build():
    data = pd.read_csv(CSV)
    # clean stray whitespace in text columns
    for c in data.select_dtypes(exclude="number").columns:
        data[c] = data[c].astype(str).str.strip()
    data = data.dropna(subset=[TARGET])

    X, y = data.drop(columns=[TARGET]), data[TARGET]
    categorical = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype).startswith("str")]
    numerical = [c for c in X.columns if c not in categorical]

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numerical),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])

    algos = {
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Linear Regression": LinearRegression(),
        "SVM": SVR(kernel="rbf", C=10),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
    }

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    models, metrics = {}, []
    for name, algo in algos.items():
        # log-transform the target: yields range from 0.5 to 15,000 across crops
        pipe = TransformedTargetRegressor(
            regressor=Pipeline([("pre", pre), ("algo", algo)]),
            func=np.log1p, inverse_func=np.expm1)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        pct_err = np.abs(pred - y_te) / np.maximum(y_te, 1e-9) * 100
        metrics.append({
            "name": name,
            "r2_log": round(r2_score(np.log1p(y_te), np.log1p(pred)), 4),
            "r2": round(r2_score(y_te, pred), 4),
            "mae": round(mean_absolute_error(y_te, pred), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
            "median_pct_err": round(float(np.median(pct_err)), 1),
        })
        models[name] = pipe

    best = max(metrics, key=lambda m: m["r2_log"])["name"]

    # option lists for the form
    districts = {s: sorted(g["District"].unique()) for s, g in data.groupby("State")}
    ranges = {c: [float(X[c].quantile(0.01)), float(X[c].quantile(0.99)), float(X[c].median())]
              for c in numerical}
    return {
        "models": models, "metrics": metrics, "best": best,
        "districts": districts,
        "crops": sorted(data["Crop"].unique()),
        "soils": sorted(data["Soil_Type"].unique()),
        "ranges": ranges, "columns": list(X.columns),
        "rows": len(data),
        "crop_median": data.groupby("Crop")[TARGET].median().round(2).to_dict(),
    }


if IS_VERCEL and os.environ.get("MODEL_CACHE_BUILD") != "1" and os.path.exists(CACHE):
    STATE = joblib.load(CACHE)
elif not IS_VERCEL and os.path.exists(CACHE) and os.path.getmtime(CACHE) > os.path.getmtime(CSV):
    STATE = joblib.load(CACHE)
elif IS_VERCEL and os.path.exists(RUNTIME_CACHE) and os.path.getmtime(RUNTIME_CACHE) > os.path.getmtime(CSV):
    STATE = joblib.load(RUNTIME_CACHE)
else:
    print("Training models (first run only)...")
    STATE = build()
    joblib.dump(STATE, RUNTIME_CACHE if IS_VERCEL else CACHE)

app = Flask(__name__)


@app.route("/")
def index():
    meta = {k: STATE[k] for k in ("districts", "crops", "soils", "ranges", "metrics",
                                   "best", "rows", "crop_median")}
    meta["units"] = UNIT_OVERRIDE
    return render_template("index.html", meta=meta)


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)
    row = {}
    try:
        for col in STATE["columns"]:
            v = body.get(col)
            if col in ("State", "District", "Crop", "Soil_Type"):
                row[col] = str(v).strip()
            else:
                row[col] = float(v)
    except (TypeError, ValueError):
        return jsonify(error="Please fill in every field with valid values."), 400

    if row["State"] not in STATE["districts"] or row["District"] not in STATE["districts"][row["State"]] \
            or row["Crop"] not in STATE["crops"] or row["Soil_Type"] not in STATE["soils"]:
        return jsonify(error="Unknown state, district, crop or soil type."), 400

    df = pd.DataFrame([row])[STATE["columns"]]
    preds = {n: float(m.predict(df)[0]) for n, m in STATE["models"].items()}
    best = STATE["best"]
    return jsonify(
        predictions={n: round(v, 2) for n, v in preds.items()},
        best=best, best_yield=round(preds[best], 2),
        total=round(preds[best] * row["Area_ha"], 2),
        unit=UNIT_OVERRIDE.get(row["Crop"], "tonnes/ha"),
        total_unit=UNIT_OVERRIDE.get(row["Crop"], "tonnes").replace("/ha", ""),
        typical=STATE["crop_median"].get(row["Crop"]),
    )


if __name__ == "__main__":
    app.run(debug=False, port=5000)
