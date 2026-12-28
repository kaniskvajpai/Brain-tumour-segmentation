"""Build the public demo replay from an authorized matching local cache and saved models."""
import argparse
import json
from pathlib import Path
import numpy as np
from tensorflow import keras
from mri_v2.models import PositionEmbedding
from mri_v2.data import read_cache, case_arrays
from mri_seg.metrics import scores, mask_counts, Evaluation

def build(cache, run, output):
    cache,run,output=Path(cache),Path(run),Path(output)
    manifest=read_cache(cache)
    report=json.loads((run/"comparison.json").read_text())
    assert manifest["scope"]=="msd-task01" and report["config"]["split_sha256"]==manifest["split_sha256"]
    assert len(manifest["cases"]["test"])==6 and manifest["slice_counts"]["test"]==211
    archs=("unet","hybrid")
    models=[keras.models.load_model(run/a/"model.keras",compile=False) for a in archs]
    evaluation=[Evaluation(.5) for _ in archs]
    xs=[];truths=[];preds=[];dices=[];zs=[]
    for case in manifest["cases"]["test"]:
        x,y,z=case_arrays(cache,"test",case)
        ix=np.round(np.linspace(0,len(x)-1,6)).astype(int)
        prob=[m(x,training=False).numpy() for m in models]
        for e,pr in zip(evaluation,prob):
            for tr,pred in zip(y,pr): e.add(case,tr,pred)
        xs.append(np.rint(x[ix]*255).astype(np.uint8))
        truths.append(y[ix,:,:,0].astype(np.uint8))
        preds.append(np.stack([(pr[ix,:,:,0]>=.5).astype(np.uint8) for pr in prob],axis=1))
        dices.append(np.asarray([[scores(mask_counts(y[i],pr[i]))["dice"] for pr in prob] for i in ix],np.float32))
        zs.append(z[ix])
    for a,e in zip(archs,evaluation):
        actual=e.result(); expected=report["models"][a]
        for k in ("dice","iou"): assert abs(actual["patient_macro"][k]-expected["patient_macro"][k])<.001
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"samples.npz",x=np.stack(xs),truth=np.stack(truths),pred=np.stack(preds),dice=np.stack(dices),z=np.stack(zs))
    (output/"comparison.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True);p.add_argument("--run",required=True);p.add_argument("--output",default="cloud_demo")
    a=p.parse_args();build(a.cache,a.run,a.output)
