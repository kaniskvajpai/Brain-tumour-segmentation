# MRI Segmentation 2.0 — reproducible comparison

[Open the GPU training notebook in Google Colab](https://colab.research.google.com/github/kaniskvajpai/Brain-tumour-segmentation/blob/mri-v2-benchmark/MRI_V2_Colab.ipynb).

This experimental branch preserves the original LGG workflow and adds a **separate** benchmark on four-modality brain MRI from Medical Segmentation Decathlon (MSD Task01). A separate [real 40-case CPU pilot](pilot/README.md) is now documented; the larger randomized Colab experiment below remains pending. The hybrid is a compact **TransUNet-inspired** architecture (CNN encoder, tokenized bottleneck, positional embeddings, two self-attention blocks, U-Net decoder), not an exact implementation or reproduction of published TransUNet. Both models are trained from scratch.

## Dataset and licensing

- [Official challenge](https://medicaldecathlon.com/), [AWS Open Data Registry](https://registry.opendata.aws/msd/), [public Task01 archive](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar).
- The archive metadata states 484 labeled training cases and 266 unlabeled challenge test cases. Inputs: FLAIR, T1w, T1gd, T2w. Labels: background, edema, non-enhancing tumor, enhancing tumor. We merge the three annotated positive labels into one binary target.
- Data is distributed under CC BY-SA 4.0. Cite Simpson et al., [A large annotated medical image dataset for the development and evaluation of segmentation algorithms](https://arxiv.org/abs/1902.09063), and [Antonelli et al., The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9). Accessed 2026-12-28. Retain credit/licence for derived data; do not upload raw images, case manifests, or clinical records to a public repository.
- We verified the source responds and the archive metadata matches these counts, labels, modality order and licence. The archive is about **7.6 GB**. Colab GPU/storage availability and download speed vary.
- This is not a clinical model, clinical performance claim, or diagnosis.

## Colab pilot

Use a free GPU runtime if available. The downloader streams the archive, retains only randomly selected matching image/mask pairs from its official labeled manifest, and keeps metadata. Even a small pilot may need to transfer most of the archive, but does not retain the full archive. Do not start a second fetch into an existing partially populated directory. If you already have the official archive, pass `--archive /path/Task01_BrainTumour.tar`.

```bash
pip install -r requirements-v2.txt
python -m mri_v2.fetch --output data/msd-pilot --max-cases 40 --seed 42
python -m mri_v2.data --data data/msd-pilot --output cache/msd-pilot --size 96 --stride 3 --scope msd-task01
python -m mri_v2.benchmark --cache cache/msd-pilot --output artifacts/msd-pilot --epochs 12 --batch 8 --base 16
```

Scale to all 484 labeled cases by omitting `--max-cases`; choose a new output/cache/run directory and set `--stride 1` for all nonblank slices. Set batch to 4 or 2 if GPU memory is insufficient. A 40-case pilot is an engineering check, not a leaderboard result or substitute for external validation.

## Evaluation design

1. Split cases before model training (approximately 70%/15%/15%; case IDs cannot cross subsets). Only labels from imagesTr are used; unlabeled imagesTs are excluded.
2. Canonicalize the paired NIfTI volumes and verify shape and affine match. Normalize each channel individually using per-volume nonzero percentiles; resize axial slices to 96×96; nearest-neighbor binary labels.
3. Retain slices with nonzero input content independently of segmentation masks. Pilot stride 3 samples every third nonblank slice, including slices without annotated lesion. **Metrics apply only to retained resized slices**, not original-resolution whole volumes. No label-selected test slices.
4. Train both models on the same cache, seed, BCE+Dice loss, optimizer, training budget and validation-loss checkpoint criterion. Model sizes differ; report parameter counts and training duration, not a claim of equal computational cost.
5. Fixed threshold 0.5; compute patient macro Dice and IoU by pooling retained slices within each test case, positive slice metrics and negative slice false-positive frequency separately. Report results without tuning on the held-out cases.

Artifacts: per-model best checkpoint, history CSV, metrics JSON and combined `comparison.json` with split-manifest checksum, parameters and scores. The hash fingerprints the split and preprocessing settings, not individual image bytes. Keep test evidence and models private until dataset and checkpoint redistribution terms are checked. Do not claim historical paper scores as this experiment's results.

## Interactive comparison

After training, keep your matching cache and model artifacts on the same authorized local machine; set environment variables to those paths if different from defaults.

```bash
python -m streamlit run App_v2.py
```

The app allows a held-out case, axial slice and displayed modality to be chosen; compares reference masks, both real predicted overlays, and patient-level metrics. It refuses mismatched manifests, and synthetic tests are explicitly labeled. There is no clinical upload workflow.

## Verification

```bash
python -m unittest discover -s tests -v
python -m tests.smoke_v2
```

Smoke tests use invented 4-channel NIfTI volumes, **not MRI**, and validate both training paths, model reload, test evaluation and Streamlit app. One-epoch toy scores are not accuracy claims. See the [genuine CPU pilot](pilot/README.md); the next step is a larger independently chosen GPU benchmark.
