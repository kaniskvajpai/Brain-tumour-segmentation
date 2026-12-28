"""Shared model inference validation for locally trusted checkpoints."""
import numpy as np


def predict_region(model, image, threshold=0.5):
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != 3 or model.input_shape[1:] != x.shape:
        raise ValueError("Image shape differs from model input shape")
    if not 0 <= threshold <= 1 or not np.isfinite(x).all():
        raise ValueError("Invalid threshold or non-finite image")
    probability = np.asarray(model(x[None], training=False))
    if probability.shape != (1, *x.shape[:2], 1) or not np.isfinite(probability).all():
        raise ValueError("Unexpected model output")
    return probability[0, ..., 0] >= threshold
