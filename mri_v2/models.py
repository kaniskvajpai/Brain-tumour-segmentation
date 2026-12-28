"""Compact matched 4-channel U-Net and TransUNet-inspired hybrid baseline."""
import tensorflow as tf
from tensorflow import keras
from mri_seg.model import bce_dice_loss, soft_dice


@keras.utils.register_keras_serializable(package="MRIv2")
class PositionEmbedding(keras.layers.Layer):
    def build(self, input_shape):
        self.position = self.add_weight(name="positions", shape=(1, int(input_shape[1]), int(input_shape[2])),
                                        initializer="random_normal", trainable=True)
    def call(self, inputs):
        return inputs + self.position


def build_model(architecture, size=96, base=16):
    if architecture not in ("unet", "hybrid") or size < 32 or size % 16 or base < 2:
        raise ValueError("Invalid architecture, size or base filters")
    L = keras.layers
    def conv(x, f):
        for _ in range(2):
            x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x)
            x = L.Activation("relu")(x)
        return x
    inp = keras.Input((size, size, 4))
    x, skips = inp, []
    for level in range(4):
        x = conv(x, base * 2**level)
        skips.append(x)
        x = L.MaxPooling2D(2)(x)
    width = base * 16
    x = conv(x, width)
    if architecture == "hybrid":
        n = size // 16
        t = L.Reshape((n*n, width))(x)
        t = PositionEmbedding()(t)
        for _ in range(2):
            norm = L.LayerNormalization()(t)
            t = L.Add()([t, L.MultiHeadAttention(num_heads=4, key_dim=max(1, width//4))(norm, norm)])
            norm = L.LayerNormalization()(t)
            ff = L.Dense(width*2, activation="gelu")(norm)
            t = L.Add()([t, L.Dense(width)(ff)])
        x = L.Reshape((n, n, width))(t)
    for level in reversed(range(4)):
        f = base * 2**level
        x = L.Conv2DTranspose(f, 2, strides=2)(x)
        x = conv(L.Concatenate()([x, skips[level]]), f)
    out = L.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x)
    return keras.Model(inp, out, name=architecture)
