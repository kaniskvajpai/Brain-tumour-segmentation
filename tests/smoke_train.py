"""Run on invented geometric fixtures to verify training and saved model, not clinical metrics."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.test_pipeline import make_fixture

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "data"
    result = Path(tmp) / "run"
    make_fixture(root)
    subprocess.run([
        sys.executable, "train.py", "--data", str(root), "--output", str(result),
        "--data-scope", "synthetic-fixture", "--epochs", "1", "--size", "32",
        "--base-filters", "2", "--batch", "2", "--deterministic"
    ], check=True)
    assert (result / "model.keras").is_file()
    metrics = json.loads((result / "metrics.json").read_text())
    assert metrics["data_scope"] == "synthetic-fixture"
    assert metrics["participants"] > 0 and metrics["slices"] > 0
    from tensorflow import keras
    from mri_seg.demo import phantom
    from mri_seg.inference import predict_region
    restored = keras.models.load_model(result / "model.keras", compile=False)
    img, _ = phantom(32)
    predicted = predict_region(restored, img)
    assert predicted.shape == (32, 32) and predicted.dtype == bool
    print("Inference helper validated on reloaded synthetic checkpoint.")
    print("Synthetic training, checkpoint reload, and test-report smoke test passed.")
