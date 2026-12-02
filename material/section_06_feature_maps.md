# Section 6 — Inspecting CNN feature maps


The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task — "Look inside the convolution layers"

You are given the Fashion-MNIST CNN from the CNN lectures. In the starter code, the convolution layers use `activation="relu"` inside `Conv2D`. Complete the four tasks below.

1. Change the model so that each convolution and its ReLU are separate layers (`Conv_1` -> `ReLU_1`, `Conv_2` -> `ReLU_2`). Keep all other settings the same. Print `model.summary()` and check that the total parameter count is still 302,026.
2. Train the model for 2 epochs (batch size 128, `validation_split=0.2`) and print the test accuracy.
3. For test image 0, calculate the `Conv_1` value of filter `f = 3` at position `(0, 0)` with NumPy (image patch x kernel, then sum, then add bias). Check that it matches the model's `Conv_1` output. Then apply ReLU yourself and check that it matches `ReLU_1`.
4. For the same image, calculate the `Conv_2` value of filter `g = 0` at position `(0, 0)` from the `Pool_1` output. Check that it matches the model's `Conv_2` output, and print the shape of the per-channel contributions.

### Starter Code / Context Provided

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)

(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train = (x_train.astype("float32") / 255.0)[..., None]   # (60000, 28, 28, 1)
x_test  = (x_test.astype("float32")  / 255.0)[..., None]   # (10000, 28, 28, 1)

def build_starter_model():
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, (2, 2), activation="relu", name="Conv_1")(inputs)
    x = layers.MaxPooling2D((2, 2), name="Pool_1")(x)
    x = layers.Conv2D(32, (2, 2), activation="relu", name="Conv_2")(x)
    x = layers.MaxPooling2D((2, 2), name="Pool_2")(x)
    x = layers.Flatten(name="Flatten")(x)
    x = layers.Dense(256, activation="relu", name="Hidden")(x)
    outputs = layers.Dense(10, activation="softmax", name="Output")(x)
    return keras.Model(inputs, outputs)

starter = build_starter_model()
starter.summary()   # 302,026 parameters
```

Helper (same pattern as Activity 1 Section 6). Run it after Task 2:

```python
probe = keras.Model(model.inputs, [model.get_layer(n).output for n in
                    ("Conv_1", "ReLU_1", "Pool_1", "Conv_2")])
img = x_test[0:1]
conv1_pre, relu1, pool1, conv2_pre = probe.predict(img, verbose=0)
W1, b1 = model.get_layer("Conv_1").get_weights()
W2, b2 = model.get_layer("Conv_2").get_weights()
print(W1.shape, conv1_pre.shape, pool1.shape, W2.shape)
```

### Expected Notebook Outputs

1. `model.summary()` with `ReLU_1` and `ReLU_2` as separate layers (0 parameters each) and 302,026 total parameters.
2. Training log for 2 epochs and the printed test accuracy.
3. Printed shapes: `W1 (2, 2, 1, 32)`, `Conv_1 (1, 27, 27, 32)`, `Pool_1 (1, 13, 13, 32)`, `W2 (2, 2, 32, 32)`.
4. Task 3: the manual value, the model value, and passing checks (before and after ReLU).
5. Task 4: the manual value, the model value, a passing check, and contributions shape `(32,)`.
6. The written interpretation (below).

### Reference Solution Code / Outline

```python
# ---- Task 1: separate Conv and ReLU ----
def build_model():
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, (2, 2), name="Conv_1")(inputs)
    x = layers.ReLU(name="ReLU_1")(x)
    x = layers.MaxPooling2D((2, 2), name="Pool_1")(x)
    x = layers.Conv2D(32, (2, 2), name="Conv_2")(x)
    x = layers.ReLU(name="ReLU_2")(x)
    x = layers.MaxPooling2D((2, 2), name="Pool_2")(x)
    x = layers.Flatten(name="Flatten")(x)
    x = layers.Dense(256, activation="relu", name="Hidden")(x)
    outputs = layers.Dense(10, activation="softmax", name="Output")(x)
    return keras.Model(inputs, outputs)

keras.utils.set_random_seed(42)
model = build_model()
model.summary()
print("Total parameters:", model.count_params())   # 302026
assert model.count_params() == starter.count_params() == 302026  # (edited)

# ---- Task 2: train ----
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.fit(x_train, y_train, batch_size=128, epochs=2,
          validation_split=0.2, verbose=2)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print("Test accuracy:", round(test_acc, 4))

```

Run the provided helper code here, after Tasks 1 and 2 and before Tasks 3 and 4:

```python
probe = keras.Model(model.inputs, [model.get_layer(n).output for n in
                    ("Conv_1", "ReLU_1", "Pool_1", "Conv_2")])
img = x_test[0:1]
conv1_pre, relu1, pool1, conv2_pre = probe.predict(img, verbose=0)
W1, b1 = model.get_layer("Conv_1").get_weights()
W2, b2 = model.get_layer("Conv_2").get_weights()
print(W1.shape, conv1_pre.shape, pool1.shape, W2.shape)
```

```python

# ---- Task 3: one Conv_1 value ----
f = 3
patch = img[0, 0:2, 0:2, 0]                         # (2, 2)
value1 = np.sum(patch * W1[:, :, 0, f]) + b1[f]
print("Manual:", value1, "Model:", conv1_pre[0, 0, 0, f])
np.testing.assert_allclose(value1, conv1_pre[0, 0, 0, f], rtol=1e-4, atol=1e-5)
np.testing.assert_allclose(max(0.0, value1), relu1[0, 0, 0, f], rtol=1e-4, atol=1e-5)
print("Task 3 OK")

# ---- Task 4: one Conv_2 value (uses all 32 input channels) ----
g = 0
patch3d = pool1[0, 0:2, 0:2, :]                     # (2, 2, 32)
contrib = np.sum(patch3d * W2[:, :, :, g], axis=(0, 1))   # (32,)
value2 = contrib.sum() + b2[g]                      # one bias, added once
print("Contributions shape:", contrib.shape)
assert contrib.shape == (32,)  # (edited)
print("Manual:", value2, "Model:", conv2_pre[0, 0, 0, g])
np.testing.assert_allclose(value2, conv2_pre[0, 0, 0, g], rtol=1e-4, atol=1e-5)
print("Task 4 OK")
```

### Verification Checks

| Check | How it is verified |
|---|---|
| ReLU separated correctly | `ReLU_1`/`ReLU_2` appear in `model.summary()` with 0 params; total is 302,026 (160 + 4,128 + 295,168 + 2,570), same as the starter |
| Model trains | 2 epochs complete; test accuracy is printed. The original 0.80 target is an indicative benchmark, not a guaranteed pass/fail threshold. (edited) |
| Correct shapes | `W1 (2,2,1,32)`, `Conv_1 (1,27,27,32)`, `Pool_1 (1,13,13,32)`, `W2 (2,2,32,32)` |
| Task 3 | Manual value matches `Conv_1` (before ReLU) and `ReLU_1` (after ReLU) |
| Task 4 | Contributions have shape `(32,)`; their sum + one bias matches `Conv_2` at (0, 0) |
| Not hard-coded | Examiner changes `f` and `g` (e.g. `f = 10`, `g = 5`) and reruns - checks must still pass |

### Interpretation Prompt

Answer in 1-2 sentences each:

1. Your Task 4 patch has 32 channels. Why does one `Conv_2` filter still give only one number at each position (and one output map)? (Expected: the filter covers all 32 channels; the 32 contributions are added together and one bias is added, so the result is one number per position, which forms one map.)
2. In Task 3 you used `W1[:, :, 0, f]` and `b1[f]` at position `(0, 0)`. Which weights would the model use at position `(10, 10)`? What CNN idea does this show? (Expected: the same weights and bias - weight sharing; this is why `Conv_1` has only (4 + 1) x 32 = 160 parameters.)

**Curriculum Reference:** Theory 1 Part 3.2 (one filter on one patch), Part 8.3-8.4 and Part 8.7 (reconstruct one Conv_2 value from the model), Part 10.3 and 10.5 (parameter counts, separate ReLU layers); Activity 1 Part 4 (Q11, Q13), Part 6 (probe model, pre/post ReLU check), Part 8 (Q23, one Conv_2 value).
