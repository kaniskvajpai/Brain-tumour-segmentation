"""Train paired models on one immutable case split, then evaluate held-out cases."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from mri_seg.metrics import Evaluation
from mri_v2.data import read_cache, case_arrays
from mri_v2.models import build_model, bce_dice_loss, soft_dice


def dataset(root, manifest, name, batch, seed):
    size = manifest["size"]
    def generate():
        cases = manifest["cases"][name]
        for case in cases:
            x, y, _ = case_arrays(root, name, case)
            yield from zip(x, y)
    ds = tf.data.Dataset.from_generator(generate, output_signature=(
        tf.TensorSpec((size,size,4), tf.float32), tf.TensorSpec((size,size,1), tf.float32)))
    ds = ds.apply(tf.data.experimental.assert_cardinality(manifest["slice_counts"][name]))
    if name == "train":
        ds = ds.shuffle(min(512, manifest["slice_counts"][name]), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch).prefetch(1)


def run(root, output, epochs=12, batch=8, base=16, seed=42, lr=1e-4):
    if min(epochs, batch) < 1 or base < 2 or lr <= 0:
        raise ValueError("Invalid training parameters")
    manifest = read_cache(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = {"scope": manifest["scope"], "split_sha256": manifest["split_sha256"],
              "size": manifest["size"], "stride": manifest["stride"], "seed": seed,
              "case_counts": {k: len(v) for k,v in manifest["cases"].items()},
              "slice_counts":manifest["slice_counts"],"epochs_requested":epochs,
              "base":base, "batch":batch,"learning_rate":lr,"threshold":0.5,
              "tensorflow": tf.__version__, "task":"binary whole annotated lesion",
              "hybrid":"TransUNet-inspired compact CNN + transformer, not exact published TransUNet"}
    (output/"config.json").write_text(json.dumps(config,indent=2))
    reports={}
    for arch in ("unet","hybrid"):
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model=build_model(arch,manifest["size"],base)
        model.compile(optimizer=keras.optimizers.Adam(lr),loss=bce_dice_loss,metrics=[soft_dice])
        folder=output/arch
        folder.mkdir()
        checkpoint=folder/"model.keras"
        start=time.monotonic()
        history=model.fit(dataset(root,manifest,"train",batch,seed),
                          validation_data=dataset(root,manifest,"validation",batch,seed),
                          epochs=epochs,verbose=2,shuffle=False,callbacks=[
                              keras.callbacks.ModelCheckpoint(str(checkpoint),monitor="val_loss",save_best_only=True),
                              keras.callbacks.CSVLogger(str(folder/"history.csv")),
                              keras.callbacks.EarlyStopping(monitor="val_loss",patience=5)])
        elapsed=time.monotonic()-start
        model=keras.models.load_model(checkpoint,compile=False)
        e=Evaluation(0.5)
        for case in manifest["cases"]["test"]:
            x,y,_=case_arrays(root,"test",case)
            for i in range(0,len(x),batch):
                probs=model(x[i:i+batch],training=False).numpy()
                for truth,pred in zip(y[i:i+batch],probs):
                    e.add(case,truth,pred)
        report={"architecture":arch,"parameters":model.count_params(),"epochs_completed":len(history.history["loss"]),
                "best_epoch":int(np.argmin(history.history["val_loss"]))+1,"training_seconds":round(elapsed,2),
                **e.result()}
        reports[arch]=report
        (folder/"metrics.json").write_text(json.dumps(report,indent=2))
    result={"config":config,"models":reports}
    (output/"comparison.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--base",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--lr",type=float,default=1e-4)
    a=p.parse_args()
    run(a.cache,a.output,a.epochs,a.batch,a.base,a.seed,a.lr)
