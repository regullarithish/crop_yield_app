import os
import tempfile
from pathlib import Path

import joblib

os.environ["VERCEL"] = "1"
os.environ["MODEL_CACHE_BUILD"] = "1"

# Importing app trains the models when there is no existing cache.
runtime_cache = Path(tempfile.gettempdir()) / "crop_yield_model_cache.joblib"
if runtime_cache.exists():
    runtime_cache.unlink()

import app

bundle_cache = Path(app.BASE) / "model_cache.joblib"
try:
    joblib.dump(app.STATE, bundle_cache, compress=3)
finally:
    if runtime_cache.exists():
        runtime_cache.unlink()

print("Prepared compressed model cache:", bundle_cache.stat().st_size, "bytes")
