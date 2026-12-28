"""Public, lightweight viewer of genuine stored held-out pilot predictions."""
from pathlib import Path
import json
import numpy as np
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Brain MRI Segmentation 2.0",layout="wide",page_icon="🧠")
st.title("Brain MRI Segmentation 2.0")
st.caption("U-Net vs TransUNet-inspired hybrid | public research portfolio")
st.warning("Research and education only. Not a diagnosis, medical device or clinical decision tool.")
st.info("Interactive replay of genuine held-out predictions from locally trained models. The public viewer does not run new inference or accept patient uploads. The full repository includes live local inference.")
report=json.loads((BASE/"comparison.json").read_text())
st.subheader("Real 40-case CPU pilot")
left,right=st.columns(2)
for col,name,label in ((left,"unet","U-Net"),(right,"hybrid","Transformer hybrid")):
    m=report["models"][name]
    col.metric(label+" patient Dice",f"{m['patient_macro']['dice']:.3f}")
    col.caption(f"Patient IoU {m['patient_macro']['iou']:.3f} · {m['parameters']:,} parameters")
st.caption("28 training / 6 validation / 6 held-out cases; 211 held-out axial slices; 6 epochs; 64×64, stride 4. Convenience sample, not clinical validation.")
@st.cache_data
def load_demo():
    with np.load(BASE/"samples.npz",allow_pickle=False) as d:
        return {k:d[k] for k in d.files}
data=load_demo()
st.subheader("Explore held-out predictions")
case=st.selectbox("Research example",list(range(len(data["x"]))),format_func=lambda n:f"Held-out example {n+1}")
n=st.slider("Sampled slice",0,data["x"].shape[1]-1,data["x"].shape[1]//2)
m=st.selectbox("Displayed MRI modality",range(4),format_func=lambda x:["FLAIR","T1w","T1gd","T2w"][x])
image=data["x"][case,n,:,:,m].astype(np.float32)/255.0
mask=data["truth"][case,n].astype(bool)
st.caption(f"Axial slice {int(data['z'][case,n])}. Six uniformly spaced slices per test case are available, without selection by mask or model performance.")
c=st.columns(4)
c[0].image(image,caption=["FLAIR","T1w","T1gd","T2w"][m],width="stretch")
c[1].image(mask.astype(float),caption="Reference mask",width="stretch")
for j,(col,label) in enumerate(zip(c[2:],["U-Net","Hybrid"])):
    pred=data["pred"][case,n,j].astype(bool)
    rgb=np.repeat(image[...,None],3,axis=-1)
    rgb[pred]=.55*rgb[pred]+.45*np.array([1.,.12,.1])
    col.image(np.clip(rgb,0,1),caption=f"{label}: Dice {data['dice'][case,n,j]:.3f}",width="stretch")
st.caption("Threshold 0.5. Some predictions miss the reference entirely; a higher aggregate score is not proof of performance on each individual slice.")
st.subheader("Reproduce the project")
st.markdown("[Full source, training notebook, metrics and genuine local dashboard screenshots](https://github.com/kaniskvajpai/Brain-tumour-segmentation/tree/mri-v2-benchmark).")
st.caption("Source: Medical Segmentation Decathlon, Task01 BrainTumour. Four-modality slices and mask-derived visualizations, CC BY-SA 4.0. Simpson et al. (arXiv:1902.09063); Antonelli et al. (doi:10.1038/s41467-022-30695-9). 8-bit display scaling and binary masks; not original MRI volumes.")
st.markdown("[Dataset](https://medicaldecathlon.com/) · [License](https://creativecommons.org/licenses/by-sa/4.0/) · [Full pilot metrics](https://github.com/kaniskvajpai/Brain-tumour-segmentation/tree/mri-v2-benchmark/docs/pilot)")
