"""Train and evaluate the U-Net on participant-disjoint LGG slice splits."""
import argparse
import csv
import json
from pathlib import Path

from mri_seg.data import discover_pairs, patient_split, load_pair
from mri_seg.metrics import Evaluation


def train(args):
    import tensorflow as tf
    from mri_seg.model import build_unet, bce_dice_loss, soft_dice
    from tensorflow import keras

    if args.epochs < 1 or args.batch < 1:
        raise ValueError("Epochs and batch size must be positive")
    tf.keras.utils.set_random_seed(args.seed)
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()
    root = Path(args.data).resolve()
    pairs = discover_pairs(root)
    splits = patient_split(pairs, args.seed, args.val_fraction, args.test_fraction)
    model = build_unet(args.size, args.base_filters)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "patient", "image", "mask"])
        for split, rows in splits.items():
            writer.writerows(
                (split, p.patient, p.image.relative_to(root).as_posix(), p.mask.relative_to(root).as_posix())
                for p in rows
            )

    def dataset(rows, training=False):
        ds = tf.data.Dataset.from_generator(
            lambda: (load_pair(p, args.size) for p in rows),
            output_signature=(
                tf.TensorSpec((args.size, args.size, 3), tf.float32),
                tf.TensorSpec((args.size, args.size, 1), tf.float32),
            ),
        )
        if training:
            ds = ds.shuffle(min(len(rows), 256), seed=args.seed, reshuffle_each_iteration=True)
        # Declare finite cardinality for Keras epoch recreation.
        return ds.apply(tf.data.experimental.assert_cardinality(len(rows))).batch(args.batch).prefetch(1)

    split_counts = {name: {"patients": len({p.patient for p in rows}), "slices": len(rows)}
                    for name, rows in splits.items()}
    config = {
        "architecture": model.name,
        "input_size": args.size,
        "channels": 3,
        "threshold": 0.5,
        "preprocessing": "Pillow RGB, bilinear resize, divide by 255; nearest-neighbor binary masks",
        "data_scope": args.data_scope,
        "seed": args.seed,
        "deterministic_ops": args.deterministic,
        "tensorflow_version": tf.__version__,
        "epochs_requested": args.epochs,
        "batch_size": args.batch,
        "base_filters": args.base_filters,
        "learning_rate": args.learning_rate,
        "split_counts": split_counts,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(split_counts, indent=2))
    model.compile(optimizer=keras.optimizers.Adam(args.learning_rate), loss=bce_dice_loss, metrics=[soft_dice])
    best = out / "model.keras"
    history = model.fit(
        dataset(splits["train"], training=True),
        validation_data=dataset(splits["validation"]),
        shuffle=False,
        epochs=args.epochs,
        callbacks=[
            keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5),
            keras.callbacks.CSVLogger(str(out / "history.csv")),
        ],
    )
    model = keras.models.load_model(best, compile=False)
    evaluation = Evaluation(threshold=config["threshold"])
    for start in range(0, len(splits["test"]), args.batch):
        rows = splits["test"][start:start + args.batch]
        xs, ys = zip(*(load_pair(p, args.size) for p in rows))
        import numpy as np
        probs = model(np.stack(xs), training=False).numpy()
        for row, y, pred in zip(rows, ys, probs):
            evaluation.add(row.patient, y, pred)
    report = {
        "data_scope": args.data_scope,
        "evaluation": "held-out participant-disjoint test split",
        "epochs_completed": len(history.history["loss"]),
        **evaluation.result(),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model and report to {out}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Extracted LGG TIFF dataset directory")
    p.add_argument("--output", required=True, help="New output directory (will not overwrite)")
    p.add_argument("--data-scope", choices=["authorized-lgg", "synthetic-fixture"], required=True,
                   help="Explicitly label the provenance of the run; never present synthetic results as MRI results")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--test-fraction", type=float, default=0.15)
    p.add_argument("--deterministic", action="store_true", help="Enable deterministic TensorFlow ops where supported")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
