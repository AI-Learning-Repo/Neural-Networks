# Section 7 — Padding, stride and pooling

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom.

## Coding task

Using the starter code (image_batch of shape (1, 28, 28, 1) and vertical_kernel):
1. Run tf.nn.conv2d followed by tf.nn.max_pool2d(ksize=2, strides=2, padding="VALID") for ("VALID", 1), ("SAME", 1), ("VALID", 2), and ("SAME", 2), printing the post-conv and post-pool (H, W) shapes.
2. Assert with np.testing.assert_allclose (atol=1e-6) that VALID and SAME match at stride=2, and that explicit bottom-right padding [[0, 0], [0, 1], [0, 1], [0, 0]] + VALID at stride=1 matches SAME at stride=1.
3. Build baseline_cnn (Conv2D(32, 2, padding="valid") -> MaxPooling2D(2) -> Conv2D(32, 2, padding="valid") -> MaxPooling2D(2) -> Flatten() -> Dense(256, activation="relu") -> Dense(10, activation="softmax")) and modified_cnn (change both Conv2D layers to padding="same" (edited)), then print model.summary() for both.

**Correction (edited):** Changing only the first convolution leaves the final feature map at `6 x 6 x 32`. Both convolutions must use SAME in the modified model to obtain the intended 7 x 7 x 32 tensor with the other settings unchanged.

## Starter code / context provided

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(_, _), (x_test_raw, _) = keras.datasets.mnist.load_data()
image_batch = x_test_raw[0:1].astype("float32")[..., np.newaxis] / 255.0

vertical_kernel = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float32).reshape(2, 2, 1, 1)
configurations = [("VALID", 1), ("SAME", 1), ("VALID", 2), ("SAME", 2)]

# TODO 1: Loop over configurations, compute conv2d + max_pool2d, and print (H, W) shapes.
# TODO 2: Assert (a) VALID s=2 == SAME s=2, and (b) explicit bottom-right pad + VALID s=1 == SAME s=1.
# TODO 3: Build baseline_cnn and modified_cnn (both Conv2D layers padding="same")  # (edited) and print summaries.
```

## Expected notebook outputs

- Shapes:
  VALID, s=1: conv (27, 27), pool (13, 13)
  SAME, s=1: conv (28, 28), pool (14, 14)
  VALID, s=2: conv (14, 14), pool (7, 7)
  SAME, s=2: conv (14, 14), pool (7, 7)
- Both np.testing.assert_allclose assertions pass with no errors.
- Summaries show Dense(256) parameters jump from 295,168 (Flatten = 1152) in baseline_cnn to 401,664 (Flatten = 1568) in modified_cnn.

## Reference solution code / outline

```python
results = {}
for pad, stride in configurations:
    conv = tf.nn.conv2d(image_batch, vertical_kernel, strides=stride, padding=pad)
    pool = tf.nn.max_pool2d(conv, ksize=2, strides=2, padding="VALID")
    results[(pad, stride)] = (conv.numpy(), pool.numpy())
    print(f"{pad}, s={stride}: conv {conv.shape[1:3]}, pool {pool.shape[1:3]}")

np.testing.assert_allclose(results[("VALID", 2)][0], results[("SAME", 2)][0], atol=1e-6)
padded = tf.pad(image_batch, [[0, 0], [0, 1], [0, 1], [0, 0]])
explicit_s1 = tf.nn.conv2d(padded, vertical_kernel, strides=1, padding="VALID").numpy()
np.testing.assert_allclose(explicit_s1, results[("SAME", 1)][0], atol=1e-6)

def build_cnn(pad_first, pad_second="valid"):  # (edited)
    return keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 2, activation="relu", padding=pad_first),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 2, activation="relu", padding=pad_second),  # (edited)
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])

baseline_cnn = build_cnn("valid")
modified_cnn = build_cnn("same", "same")  # (edited)
baseline_cnn.summary()
modified_cnn.summary()
```

## Verification checks

- results[("VALID", 1)][1].shape == (1, 13, 13, 1) and results[("SAME", 1)][1].shape == (1, 14, 14, 1).
- Both assert_allclose checks pass without error.
- Conv2D parameter counts stay identical (160 and 4,128) in both model summaries.

## Interpretation prompt

In 1–2 sentences, explain why Dense(256) parameters increase from 295,168 to 401,664 in modified_cnn while Conv2D parameters stay unchanged, and why baseline_cnn weights cannot be loaded directly into modified_cnn.

## Model interpretation answer

Using padding="same" in both convolutions (edited) yields a 7 x 7 x 32 tensor (1,568 flattened inputs instead of 1,152), increasing Dense(256) weights while Conv2D parameters depend only on kernel size and channel counts; consequently, baseline_cnn's (1152, 256) dense weight matrix is shape-incompatible with modified_cnn. The convolutional weights remain shape-compatible, but the complete baseline weights cannot be loaded directly. (edited)

**Curriculum reference:** Activity 2 (Sec. 2, 3, 5); Theory 2 (Sec. 2.2, 4.3, 6.1–6.2)
