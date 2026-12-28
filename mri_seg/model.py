"""Compact 2D U-Net baseline; deliberately not named TransUNet."""
import tensorflow as tf
from tensorflow import keras


def build_unet(size: int = 128, base_filters: int = 32):
    if size < 16 or size % 16:
        raise ValueError("Input size must be a multiple of 16 and at least 16")
    if base_filters < 1:
        raise ValueError("Base filters must be positive")
    def block(x, filters):
        for _ in range(2):
            x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation("relu")(x)
        return x

    inputs = keras.Input(shape=(size, size, 3))
    x = inputs
    skips = []
    for level in range(4):
        x = block(x, base_filters * 2 ** level)
        skips.append(x)
        x = keras.layers.MaxPooling2D(2)(x)
    x = block(x, base_filters * 16)
    for level in reversed(range(4)):
        filters = base_filters * 2 ** level
        x = keras.layers.Conv2DTranspose(filters, kernel_size=2, strides=2)(x)
        x = keras.layers.Concatenate()([x, skips[level]])
        x = block(x, filters)
    out = keras.layers.Conv2D(1, kernel_size=1, activation="sigmoid")(x)
    return keras.Model(inputs, out, name="unet_2d")


def soft_dice(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=(1, 2, 3))
    total = tf.reduce_sum(y_true + y_pred, axis=(1, 2, 3))
    return tf.reduce_mean((2 * intersection + 1e-6) / (total + 1e-6))


def bce_dice_loss(y_true, y_pred):
    return tf.reduce_mean(keras.losses.binary_crossentropy(y_true, y_pred)) + 1 - soft_dice(y_true, y_pred)
