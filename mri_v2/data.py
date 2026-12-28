"""MSD Task01: labeled NIfTI cases -> patient-disjoint, axial 2D caches."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image

SOURCE = "Medical Segmentation Decathlon Task01_BrainTumour"
MODALITIES = ["FLAIR", "T1w", "T1gd", "T2w"]
SPLITS = ("train", "validation", "test")


def discover(root):
    root = Path(root)
    images = {p.name: p for p in (root / "imagesTr").glob("BRATS_*.nii.gz")}
    labels = {p.name: p for p in (root / "labelsTr").glob("BRATS_*.nii.gz")}
    # The official MSD archive names each volume BRATS_<id>.nii.gz.
    if not images or images.keys() != labels.keys():
        raise ValueError("Expected matching BRATS_*.nii.gz in imagesTr and labelsTr; no unlabeled imagesTs.")
    if any(not re.fullmatch(r"BRATS_\d+\.nii\.gz", n) for n in images):
        raise ValueError("Unexpected case naming; inspect dataset before proceeding.")
    return {k.removesuffix(".nii.gz"): (images[k], labels[k]) for k in sorted(images)}


def split_cases(case_ids, seed=42, max_cases=None):
    ids = sorted(set(case_ids))
    if len(ids) != len(case_ids):
        raise ValueError("Duplicate case IDs")
    rng = np.random.default_rng(seed)
    ids = rng.permutation(ids).tolist()
    if max_cases is not None:
        if not 8 <= max_cases <= len(ids):
            raise ValueError("--max-cases must be between 8 and the available labeled cases")
        ids = ids[:max_cases]
    if len(ids) < 8:
        raise ValueError("At least 8 labeled cases are required")
    val = max(1, round(.15 * len(ids)))
    test = max(1, round(.15 * len(ids)))
    return {"train": sorted(ids[val+test:]), "validation": sorted(ids[:val]),
            "test": sorted(ids[val:val+test])}


def preprocess(image_path, label_path, size, stride):
    """Normalize each modality per volume, use only input-defined nonblank slices."""
    import nibabel as nib
    image = nib.as_closest_canonical(nib.load(str(image_path)))
    label = nib.as_closest_canonical(nib.load(str(label_path)))
    x = image.get_fdata(dtype=np.float32)
    y = label.get_fdata(dtype=np.float32)
    if (x.ndim != 4 or x.shape[-1] != 4 or x.shape[:3] != y.shape or
        not np.allclose(image.affine, label.affine, atol=1e-3)):
        raise ValueError("Expected aligned four-modal image and 3D mask")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError("Nonfinite image or unexpected MSD label")
    nonblank = np.any(x != 0, axis=(0, 1, 3))
    # Normalization is per case, independent of other cases and labels.
    for c in range(4):
        channel = x[..., c]
        fg = channel != 0
        if not fg.any():
            continue
        lo, hi = np.percentile(channel[fg], [1, 99])
        normalized = np.zeros_like(channel)
        if hi > lo:
            normalized[fg] = np.clip((channel[fg] - lo) / (hi - lo), 0, 1)
        x[..., c] = normalized
    selected = np.flatnonzero(nonblank)[::stride]
    if not len(selected):
        raise ValueError("Empty brain volume")
    xs, ys = [], []
    for z in selected:
        # Transpose axial slice consistently (rows=y, columns=x).
        xs.append(np.stack([np.asarray(Image.fromarray(x[:, :, z, c].T).resize(
            (size, size), Image.Resampling.BILINEAR)) for c in range(4)], axis=-1))
        mask = (y[:, :, z].T > 0).astype(np.uint8)
        ys.append(np.asarray(Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST))[..., None])
    return np.asarray(xs, np.float16), np.asarray(ys, np.uint8), selected.astype(np.int16)


def prepare(root, output, size=96, stride=3, max_cases=None, seed=42, scope="msd-task01"):
    if size < 32 or size % 16 or stride < 1:
        raise ValueError("Size must be a multiple of 16 >=32; stride must be positive.")
    if scope not in ("msd-task01", "synthetic-fixture"):
        raise ValueError("Unknown data scope")
    pairs = discover(root)
    split = split_cases(list(pairs), seed, max_cases)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(source=SOURCE if scope == "msd-task01" else "Invented NIfTI fixtures",
                    scope=scope, seed=seed, size=size, stride=stride, modalities=MODALITIES,
                    available_cases=len(pairs), cases=split, slice_counts={})
    for name, cases in split.items():
        (output / name).mkdir()
        count = 0
        for case in cases:
            x, y, z = preprocess(*pairs[case], size, stride)
            np.savez_compressed(output / name / (case + ".npz"), x=x, y=y, z=z)
            count += len(x)
            print(name, case, len(x), flush=True)
        manifest["slice_counts"][name] = count
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["split_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def read_cache(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    fingerprint = manifest.pop("split_sha256")
    if hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != fingerprint:
        raise ValueError("Cache manifest checksum mismatch")
    manifest["split_sha256"] = fingerprint
    all_ids = [case for name in SPLITS for case in manifest["cases"][name]]
    if len(all_ids) != len(set(all_ids)) or any(not manifest["cases"][s] for s in SPLITS):
        raise ValueError("Patient split overlap or empty split")
    for name in SPLITS:
        expected = {case + ".npz" for case in manifest["cases"][name]}
        if {p.name for p in (root / name).glob("*.npz")} != expected:
            raise ValueError("Cache file set differs from manifest")
    return manifest


def case_arrays(root, split, case):
    with np.load(Path(root) / split / (case + ".npz"), allow_pickle=False) as f:
        return f["x"].astype(np.float32), f["y"].astype(np.float32), f["z"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--max-cases", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scope", required=True, choices=["msd-task01", "synthetic-fixture"])
    a = p.parse_args()
    prepare(a.data, a.output, a.size, a.stride, a.max_cases, a.seed, a.scope)
