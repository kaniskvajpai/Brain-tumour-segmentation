# Actual real-MRI pilot — 28 December 2026

This is a small **real-data engineering benchmark**, not clinical validation or a reproduction of a published TransUNet score. Source: Medical Segmentation Decathlon Task01 BrainTumour, distributed CC BY-SA 4.0 ([official challenge](https://medicaldecathlon.com/), [AWS registry](https://registry.opendata.aws/msd/), Simpson et al. [arXiv:1902.09063](https://arxiv.org/abs/1902.09063), Antonelli et al. [doi:10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9)). Archive ETag `"dfd1b5a5df62dadb48cad3d347148c70-907"`; 7,608,266,240 bytes.

## Evaluation

40 complete image/mask pairs, **first 40 training-image members in official archive order**, a convenience sample (not a random sample of all 484 cases). Data split seed 42: 28/6/6 cases, 980/202/211 sampled slices. Four modalities, binary union of three annotated regions, per-case nonzero percentile normalization, axial 64×64 slices, stride 4. No label-based evaluation-slice selection. Both models trained for six epochs, batch 8, base filters 8, Adam 1e-4, BCE+Dice, best validation-loss checkpoint, fixed 0.5 threshold. TensorFlow CPU 2.21.0. The saved comparison uses the same held-out cases and never uses unlabeled challenge test scans.

| Held-out metric | U-Net | TransUNet-inspired hybrid |
|---|---:|---:|
| Patient-macro Dice | 0.5833 | 0.6258 |
| Patient-macro IoU | 0.4225 | 0.4752 |
| Positive-reference slice Dice | 0.4988 | 0.5596 |
| Negative-reference slices with predicted foreground | 36.19% | 8.57% |
| Parameters | 488,097 | 755,105 |
| Training time (CPU, seconds) | 100.50 | 115.63 |

The hybrid's higher observed Dice and lower false-positive slice frequency on this particular small test split are promising, but not proof that the architecture generalizes better. The hybrid has about 55% more parameters. Many limitations remain: six held-out cases, convenience sample, subsampled low-resolution slices, single seed and no external validation or confidence intervals. The false-positive measure is slice-level, **not a diagnostic false-positive rate**. No historical results are attributed to these models.

Evidence: [actual comparison JSON](comparison.json); [U-Net training history](unet_history.csv); [hybrid training history](hybrid_history.csv). Both model checkpoints were saved and reloaded; the real-held-out-case Streamlit UI was also exercised successfully via AppTest. Raw cases, case-level manifests, cache, and model weights are not published here.

## Verified local dashboard

Original screenshots from the project owner's Windows Streamlit session, 28 Dec 2026. The original screenshots show localhost. A separate [public Streamlit viewer](https://kanishk-mri-segmentation.streamlit.app/) has since been deployed; it interactively replays authentic held-out predictions, not new inference.

![Actual local dashboard metrics](../screenshots/mri-dashboard-overview.png)

![T2w held-out axial slice 88, actual reference and predicted overlays](../screenshots/mri-t2w-prediction.png)

*Example slice: U-Net Dice 0.500; hybrid Dice 0.000. The aggregate hybrid advantage does not imply success on every slice.*

![FLAIR held-out axial slice 68, actual failure example](../screenshots/mri-flair-failure-example.png)

*Example slice: U-Net Dice 0.049; hybrid Dice 0.000. These are genuine failure cases, not a diagnosis.*

MRI portions of these screenshots are 64×64 resized derived visualizations of the publicly licensed MSD Task01 dataset, with red experimental prediction overlays. Dataset attribution: Simpson et al. ([arXiv:1902.09063](https://arxiv.org/abs/1902.09063)), Antonelli et al. ([DOI](https://doi.org/10.1038/s41467-022-30695-9)); [source](https://medicaldecathlon.com/); imaging content and its adaptations CC BY-SA 4.0 ([license](https://creativecommons.org/licenses/by-sa/4.0/)). Original screenshot bytes preserved; the displayed imaging content is not raw source volumes or participant manifests.

## Reproduce this pilot

```bash
pip install -r requirements-v2.txt
python -m mri_v2.fetch_prefix_pilot
python -m mri_v2.data --data data/msd-range40 --output cache/msd-range40-64 --size 64 --stride 4 --scope msd-task01
python -m mri_v2.benchmark --cache cache/msd-range40-64 --output artifacts/msd-range40-64 --epochs 6 --batch 8 --base 8
```

The prefix downloader uses HTTP ranges to read the first 40 training-image members, then matching labels at the tail; it checks tar headers, matching dataset metadata and one fixed source ETag across requests. It may fail if the official archive layout changes; use the original manifest-based downloader for other subsets. CPU/GPU numerical outcomes may vary. For a more defensible benchmark, use a larger independently chosen split, identical training protocol, more epochs selected by validation, and a fresh untouched test population. Do not select hyperparameters based on these held-out results.

**Research and education only—not a medical device or diagnosis.**
