"""Research-only comparison UI for locally evaluated MSD cases."""
import json
import os
from pathlib import Path
import numpy as np
import streamlit as st
from mri_seg.metrics import scores, mask_counts
from mri_v2.data import read_cache, case_arrays, MODALITIES

st.set_page_config(page_title="MRI Segmentation 2.0",layout="wide")
st.title("Brain MRI Segmentation 2.0")
st.caption("U-Net vs TransUNet-inspired hybrid • whole annotated lesion • research demo")
st.warning("Research only. Not a diagnosis, medical device, or clinical decision tool.")
cache=Path(os.environ.get("MRI_V2_CACHE","cache/msd-pilot"))
run=Path(os.environ.get("MRI_V2_RUN","artifacts/msd-pilot"))
if not (cache/"manifest.json").is_file() or not (run/"comparison.json").is_file():
    st.info("No completed evaluated MRI benchmark is configured. Train both models using the notebook or CLI.")
    st.code("python -m mri_v2.benchmark --cache cache/msd-pilot --output artifacts/msd-pilot\npython -m streamlit run App_v2.py",language="bash")
    st.stop()
manifest=read_cache(cache)
report=json.loads((run/"comparison.json").read_text())
if report["config"]["split_sha256"]!=manifest["split_sha256"] or report["config"]["scope"]!=manifest["scope"]:
    st.error("Run and cache do not match.");st.stop()
if manifest["scope"]=="synthetic-fixture":
    st.warning("Synthetic fixture test only. These are not real MRI segmentation results.")
else:
    st.info(f"MSD labeled case subset: {manifest['available_cases']} available locally, "
            f"{len(manifest['cases']['test'])} held-out test cases. Slice stride {manifest['stride']}.")
cols=st.columns(2)
for col,arch in zip(cols,("unet","hybrid")):
    r=report["models"][arch]["patient_macro"]
    col.metric(arch.upper()+" patient Dice",f"{r['dice']:.3f}")
    col.caption(f"Patient IoU {r['iou']:.3f} | {report['models'][arch]['parameters']:,} parameters")
@st.cache_resource
def load(path,mtime):
    from mri_v2 import models  # register PositionEmbedding before loading
    from tensorflow import keras
    return keras.models.load_model(path,compile=False)

case=st.selectbox("Held-out research case",manifest["cases"]["test"])
x,y,z=case_arrays(cache,"test",case)
index=st.slider("Slice index",0,len(x)-1,len(x)//2) if len(x)>1 else 0
channel=st.selectbox("Displayed modality",range(4),format_func=lambda i: MODALITIES[i])
image=x[index,:,:,channel]
truth=y[index,:,:,0]
st.caption(f"Axial slice {int(z[index])}; only one of four input modalities displayed.")
cols=st.columns(4)
cols[0].image(image,caption=MODALITIES[channel],width="stretch")
cols[1].image(truth,caption="Reference mask",width="stretch")
for col, arch in zip(cols[2:],("unet","hybrid")):
    p=run/arch/"model.keras"
    model=load(str(p),p.stat().st_mtime_ns)
    prob=model(x[index:index+1],training=False).numpy()[0,:,:,0]
    mask=prob>=.5
    rgb=np.repeat(image[...,None],3,axis=-1)
    rgb[mask]=.55*rgb[mask]+.45*np.array([1.,.12,.1])
    d=scores(mask_counts(truth,prob))
    col.image(np.clip(rgb,0,1),caption=f"{arch}: Dice {d['dice']:.3f}",width="stretch")
st.caption("Fixed threshold 0.5. Masks are experimental predictions; not evidence of illness or its absence.")
