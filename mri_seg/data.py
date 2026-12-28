"""Pair LGG slices, enforce patient-disjoint splits, and share preprocessing."""
from dataclasses import dataclass
from pathlib import Path
import random
import re
import numpy as np
from PIL import Image

PATIENT_RE = re.compile(r"^(TCGA[-_][A-Z0-9]+[-_][A-Z0-9]+)(?:[-_]|$)", re.I)


@dataclass(frozen=True)
class Pair:
    image: Path
    mask: Path
    patient: str


def patient_id(name: str) -> str:
    """TCGA participant barcode, not the acquisition/date or slice number."""
    match = PATIENT_RE.match(name)
    if not match:
        raise ValueError(f"Expected TCGA participant barcode in {name!r}")
    return match.group(1).upper().replace("_", "-")


def discover_pairs(root: Path) -> list[Pair]:
    """Find exact image/mask pairs inside the extracted LGG TIFF dataset."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    pairs = []
    seen = set()
    for mask in sorted(root.rglob("*")):
        if (not mask.is_file() or mask.suffix.lower() not in {".tif", ".tiff"}
                or not mask.stem.lower().endswith("_mask")):
            continue
        image = mask.with_name(mask.stem[:-5] + mask.suffix)
        if not image.is_file():
            raise ValueError(f"Missing image paired with {mask.relative_to(root)}")
        patient = patient_id(image.name)
        # The supplied archives may contain duplicate folder trees.
        key = (patient, image.name.lower())
        if key in seen:
            raise ValueError("Duplicate participant/slice found; supply only one extracted dataset tree")
        seen.add(key)
        pairs.append(Pair(image, mask, patient))
    if not pairs:
        raise ValueError("No *_mask.tif or *_mask.tiff pairs found")
    return pairs


def patient_split(pairs: list[Pair], seed: int = 42,
                  val_fraction: float = 0.15, test_fraction: float = 0.15) -> dict:
    """Deterministic patient-level train/validation/test partition."""
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    patients = sorted({p.patient for p in pairs})
    n = len(patients)
    if n < 3:
        raise ValueError("At least three distinct participants are required")
    random.Random(seed).shuffle(patients)
    n_val = max(1, round(n * val_fraction))
    n_test = max(1, round(n * test_fraction))
    if n_val + n_test >= n:
        raise ValueError("Split leaves no training participants")
    groups = {
        "validation": set(patients[:n_val]),
        "test": set(patients[n_val:n_val + n_test]),
        "train": set(patients[n_val + n_test:]),
    }
    return {split: [p for p in pairs if p.patient in members] for split, members in groups.items()}


def preprocess_image(image: Image.Image, size: int) -> np.ndarray:
    """Three-channel 8-bit input, resized then mapped to [0, 1]."""
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def load_pair(pair: Pair, size: int) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(pair.image) as image, Image.open(pair.mask) as mask:
        if image.size != mask.size:
            raise ValueError(f"Image and mask dimensions differ: {pair.image.name}")
        x = preprocess_image(image, size)
        m = mask.convert("L").resize((size, size), Image.Resampling.NEAREST)
        y = (np.asarray(m) > 0).astype(np.float32)[..., None]
    return x, y
