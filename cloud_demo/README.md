# Public Streamlit research viewer

**Live public deployment:** [Brain MRI Segmentation 2.0](https://kanishk-mri-segmentation.streamlit.app/) (verified 28 Dec 2026).

The hosted viewer is intentionally lightweight: it replays stored, genuine predicted masks from the trained 40-case pilot, rather than loading TensorFlow or accepting medical uploads. Full live inference remains in App_v2.py. The numerical benchmark and checkpoints are unchanged.

Each of the six held-out cases contributes six uniformly spaced positions among retained nonblank axial slices (indices rounded from linspace), regardless of annotation or model performance. The sample contains all four input modalities for display as uint8 normalized 64×64 images, binary reference and predicted masks, actual per-slice Dice, and axial indices. Case identifiers and raw source volumes are absent. The source models were reloaded and aggregate metrics recalculated over all 211 held-out slices, matching the published pilot to 0.001.

The imaging data and derived visualizations are from the publicly licensed Medical Segmentation Decathlon Task01 BrainTumour collection, CC BY-SA 4.0. Cite Simpson et al. (arXiv:1902.09063) and Antonelli et al. (doi:10.1038/s41467-022-30695-9). [Source](https://medicaldecathlon.com/) · [license](https://creativecommons.org/licenses/by-sa/4.0/). The demo data adaptations use the same licence. Model outputs are experimental, not clinical.

## Deploy on Streamlit Community Cloud

Repository: `kaniskvajpai/Brain-tumour-segmentation`  
Branch: `mri-v2-benchmark`  
Main file: `cloud_demo/app.py`  
Python: 3.12 recommended. The entrypoint's requirements.txt only installs lightweight dependencies.

After signing into [Streamlit Community Cloud](https://share.streamlit.io/) with the repository owner's GitHub account, choose Create app, deploy an existing app, select the above repo/branch/path, and deploy. The viewer is deployed and publicly accessible at the verified URL above.

## Local check

```bash
python -m pip install -r cloud_demo/requirements.txt
python -m streamlit run cloud_demo/app.py
```
