"""Deterministic invented phantom for UI-only demonstration."""
import numpy as np


def phantom(size: int = 128):
    """Generate an abstract geometric input and a declared toy region label."""
    yy, xx = np.mgrid[-1:1:complex(0, size), -1:1:complex(0, size)]
    body = (xx / 0.76) ** 2 + (yy / 0.93) ** 2 <= 1
    region = ((xx - 0.27) / 0.20) ** 2 + ((yy + 0.18) / 0.16) ** 2 <= 1
    rng = np.random.default_rng(42)
    texture = np.clip((0.43 + rng.normal(0, 0.05, size=(size, size))) * body, 0, 1)
    texture[region] = 0.78
    rgb = np.repeat(texture[..., None], 3, axis=-1)
    return rgb.astype(np.float32), region


def overlay(image, mask, opacity: float = 0.45):
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if image.shape != (*mask.shape, 3):
        raise ValueError("RGB image and mask shapes must agree")
    if not 0 <= opacity <= 1 or not np.isfinite(image).all():
        raise ValueError("Opacity must be within [0,1] and image finite")
    mixed = image.copy()
    mixed[mask] = (1 - opacity) * image[mask] + opacity * np.array([1.0, 0.22, 0.33])
    return np.clip(mixed, 0, 1)
