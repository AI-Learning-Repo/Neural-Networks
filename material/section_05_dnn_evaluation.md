# Section 4 — Reusable dense networks

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

This challenge is a shortened version of **Week 3 Activity 1: Classifying Handwritten Digits with a Deep Neural Network (MNIST)**. It reuses that activity's data split, `Flatten → Dense(ReLU) → Dense(softmax)` model, Adam optimizer and sparse categorical cross-entropy loss. Early stopping, plots and the confusion matrix are left out.

**Your job:** load MNIST and CIFAR-10 and put them in the shape a Dense network expects. Then **modify** the Activity 1 model builder so that one function works for both datasets, check its parameter counts against the formula, and compare a shallow and a deep network.

**Rules**
- **Run the setup cell and the Task 1 loader cell first.** The CIFAR-10 download (~170 MB) may take varying amounts of time. (edited)
- Run the cells in order. Do **not** edit cells marked `CHECK`. If a `CHECK` cell fails, fix your code above it.
- Gemini may help you write code.
- GPU is optional. Training time varies with the runtime. (edited)

**Visible outputs required when you submit:** all `CHECK` cells pass, the `model.summary()` output for `cifar_deep`, the training logs and results table from Task 4, and your written answers in Task 5.

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
print("TensorFlow:", tf.__version__)
```


## Task 1 — Prepare the data

The cell below loads both datasets and prints their raw shapes. Run it and read the output.

```python
(xm_full, ym_full), (xm_test_raw, ym_test) = keras.datasets.mnist.load_data()
import io, pandas as pd; from PIL import Image
def load_cifar10():  # same data as keras.datasets.cifar10, from a mirror
    url = "https://huggingface.co/api/datasets/uoft-cs/cifar10/parquet/plain_text/{}/0.parquet"
    out = []
    for split in ("train", "test"):
        df = pd.read_parquet(url.format(split))
        x = np.stack([np.array(Image.open(io.BytesIO(b["bytes"]))) for b in df["img"]])
        out.append((x, df["label"].to_numpy(dtype="uint8").reshape(-1, 1)))
    return tuple(out)
try:  # (edited) fall back to the standard loader if the mirror fails
    (xc_full, yc_full), (xc_test_raw, yc_test) = load_cifar10()
except Exception:
    (xc_full, yc_full), (xc_test_raw, yc_test) = keras.datasets.cifar10.load_data()

for name, arr in [("MNIST images", xm_full), ("MNIST labels", ym_full),
                  ("CIFAR-10 images", xc_full), ("CIFAR-10 labels", yc_full)]:
    print(f"{name:16s} shape={arr.shape}  dtype={arr.dtype}  min={arr.min()}  max={arr.max()}")
```


Complete the next cell.

- **MNIST:** as in Activity 1, use the first 48,000 training images for training and the last 12,000 for validation.
- **CIFAR-10:** use the first 40,000 training images for training and the last 10,000 for validation.
- Convert every training and validation image array to `float32` and scale it to the range 0–1. (edited)
- CIFAR-10 labels arrive with shape `(N, 1)`. Turn them into 1-D arrays of shape `(N,)` so they match the MNIST labels.

Do not use the test sets in this challenge.

```python
# TODO 1: fill in the eight arrays below.
x_mnist_train = None
y_mnist_train = None
x_mnist_val   = None
y_mnist_val   = None

x_cifar_train = None
y_cifar_train = None
x_cifar_val   = None
y_cifar_val   = None
```


```python
# CHECK 1 — do not edit
assert x_mnist_train.shape == (48000, 28, 28) and x_mnist_val.shape == (12000, 28, 28)
assert x_cifar_train.shape == (40000, 32, 32, 3) and x_cifar_val.shape == (10000, 32, 32, 3)
assert y_mnist_train.shape == (48000,) and y_mnist_val.shape == (12000,)
assert y_cifar_train.shape == (40000,) and y_cifar_val.shape == (10000,), "CIFAR-10 labels must be 1-D"
for arr in (x_mnist_train, x_mnist_val, x_cifar_train, x_cifar_val):
    assert arr.dtype == np.float32 and arr.min() >= 0.0 and arr.max() <= 1.0, "images must be float32 in [0, 1]"
print("CHECK 1 passed")
print("One MNIST image:", x_mnist_train[0].shape, "| one CIFAR-10 image:", x_cifar_train[0].shape)
```


## Task 2 — One builder for both datasets

The cell below contains `build_model()` exactly as it appears in Activity 1. It hard-codes the input shape `(28, 28)` and two hidden layers of 256 units, so it only works for MNIST.

**2a.** **Modify** it into `build_dnn(input_shape, hidden_units, name="DNN")`. The function must return a Keras model with this structure:
`Input(input_shape) → Flatten → one Dense(units, activation="relu") for each entry of hidden_units, in order → Dense(10, activation="softmax")`.
For example, `hidden_units=[128, 64]` means two hidden layers, with 128 units and then 64 units.

**2b.** Write `expected_params(input_shape, hidden_units)`. It must compute the number of trainable parameters **without Keras**, using the dense-layer formula from Activity 1: a layer with `m` inputs and `n` units has `m × n + n` parameters.

*CHECK 2 raises a `NameError` until `build_dnn` exists.*

```python
# Activity 1 version, MNIST only. TODO 2a: modify this into build_dnn(input_shape, hidden_units, name="DNN").
def build_model():
    inputs = keras.Input(shape=(28, 28), name="Image")
    h = layers.Flatten(name="Flatten")(inputs)
    h = layers.Dense(256, activation="relu", name="Hidden_1")(h)
    h = layers.Dense(256, activation="relu", name="Hidden_2")(h)
    outputs = layers.Dense(10, activation="softmax", name="Digit_probabilities")(h)
    return keras.Model(inputs=inputs, outputs=outputs, name="MNIST_DNN")


def expected_params(input_shape, hidden_units, n_classes=10):
    # TODO 2b: do not call Keras here
    raise NotImplementedError
```


```python
# CHECK 2 — do not edit
import inspect
try:
    _src = inspect.getsource(expected_params)
    assert not any(w in _src for w in ("count_params", "build_dnn", "keras", "layers.")),         "expected_params must use the m*n + n formula, not Keras"
except OSError:
    print("note: source of expected_params not available; the examiner will read it")
act = lambda l: getattr(l.activation, "__name__", "")
configs = [((28, 28), [256, 256]), ((28, 28), [256]), ((28, 28), [512, 128, 32]),
           ((32, 32, 3), [256, 256]), ((32, 32, 3), [256]), ((32, 32, 3), [128, 64])]
for shape, hidden in configs:
    m = build_dnn(shape, hidden)
    assert m.count_params() == expected_params(shape, hidden), (shape, hidden)
    assert m.output_shape == (None, 10)
    kinds = [type(l).__name__ for l in m.layers]
    assert kinds.count("Flatten") == 1 and kinds.count("Dense") == len(hidden) + 1, kinds
    dense = [l for l in m.layers if isinstance(l, layers.Dense)]
    assert [l.units for l in dense] == list(hidden) + [10], "hidden layer sizes must follow hidden_units in order"
    assert all(act(l) == "relu" for l in dense[:-1]), "put the activation inside Dense: Dense(units, activation='relu')"
    assert act(dense[-1]).startswith("softmax"), "put the activation inside Dense: Dense(10, activation='softmax')"
assert expected_params((28, 28), [256, 256]) == 269322, "should match Activity 1's MNIST_DNN"
assert expected_params((32, 32, 3), [128, 64]) == 402250
print("CHECK 2 passed")
```


## Task 3 — Build and inspect the two deep models

Use `build_dnn` with the same hidden layers as Activity 1 (`[256, 256]`). Build:
- `mnist_deep` for MNIST images
- `cifar_deep` for CIFAR-10 images

Take each input shape from the data arrays (for example `x_mnist_train.shape[1:]`), not from typed numbers. Show `cifar_deep.summary()` and print the parameter count of each model.

```python
# TODO 3
mnist_deep = None
cifar_deep = None
```


```python
# CHECK 3 — do not edit
flat_m = next(l for l in mnist_deep.layers if isinstance(l, layers.Flatten)).output.shape
flat_c = next(l for l in cifar_deep.layers if isinstance(l, layers.Flatten)).output.shape
print("Flatten output  MNIST:", flat_m, "| CIFAR-10:", flat_c)
assert tuple(flat_m) == (None, 784) and tuple(flat_c) == (None, 3072)
assert mnist_deep.count_params() == 269322
assert cifar_deep.count_params() == 855050
print("CHECK 3 passed")
```


## Task 4 — Shallow vs. deep, MNIST vs. CIFAR-10

The helper below is the compile-and-fit code from Activity 1 with fewer epochs. It is already written. Do not change the epochs, batch size or learning rate, so results can be compared across students.

Train **three** models, each built fresh with `keras.utils.set_random_seed(42)` immediately before building it:

| Name | Dataset | `hidden_units` |
|---|---|---|
| `MNIST_deep` | MNIST | `[256, 256]` |
| `CIFAR_shallow` | CIFAR-10 | `[256]` |
| `CIFAR_deep` | CIFAR-10 | `[256, 256]` |

Collect the three dictionaries the helper returns in a list called `results`. Then print a table with one row per model and these columns: name, parameters, final training accuracy, final validation accuracy.

```python
def train_and_report(name, model, x_train, y_train, x_val, y_val, epochs=3):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    hist = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                     batch_size=64, epochs=epochs, verbose=2)
    return {"name": name,
            "params": model.count_params(),
            "train_acc": hist.history["accuracy"][-1],
            "val_acc": hist.history["val_accuracy"][-1]}
```


```python
# TODO 4: train the three models, fill `results`, print the table
results = []
```


```python
# CHECK 4 — do not edit
by_name = {r["name"]: r for r in results}
assert set(by_name) == {"MNIST_deep", "CIFAR_shallow", "CIFAR_deep"}, by_name.keys()
assert by_name["CIFAR_shallow"]["params"] == 789258
assert by_name["CIFAR_deep"]["params"] == 855050
print("MNIST validation accuracy:", by_name["MNIST_deep"]["val_acc"])  # (edited) diagnostic, not a guaranteed threshold
print("CIFAR-10 validation accuracy:", by_name["CIFAR_deep"]["val_acc"])  # (edited)
print("CHECK 4 passed")
```


## Task 5 — Interpretation

Answer in the markdown cell below. Use the numbers from **your own** outputs.

**5a.** In your table, `CIFAR_deep` has a whole extra hidden layer compared with `CIFAR_shallow`, yet its parameter count is less than 10% higher. Using the layer-by-layer counts (from `cifar_deep.summary()`, or computed with `m × n + n`), explain why. Answer in 1–2 sentences.

**5b.** Use your Task 4 table. Compare the MNIST and CIFAR-10 validation accuracies, then the shallow and deep CIFAR-10 results. Give one reason, based on the data or on what `Flatten` does, why a Dense network finds CIFAR-10 harder. Answer in 2–3 sentences.

**5a.** _your answer_

**5b.** _your answer_

## Reference solution

The following code replaces the corresponding TODO cells. Run the supplied setup, helper and CHECK cells in their original positions.

### Task 1

```python
x_mnist_train = xm_full[:48000].astype("float32") / 255.0
y_mnist_train = ym_full[:48000]
x_mnist_val   = xm_full[48000:].astype("float32") / 255.0
y_mnist_val   = ym_full[48000:]

x_cifar_train = xc_full[:40000].astype("float32") / 255.0
y_cifar_train = yc_full[:40000].reshape(-1)
x_cifar_val   = xc_full[40000:].astype("float32") / 255.0
y_cifar_val   = yc_full[40000:].reshape(-1)
```


### Task 2

```python
def build_dnn(input_shape, hidden_units, name="DNN"):
    inputs = keras.Input(shape=input_shape, name="Image")
    h = layers.Flatten(name="Flatten")(inputs)
    for i, units in enumerate(hidden_units, start=1):
        h = layers.Dense(units, activation="relu", name=f"Hidden_{i}")(h)
    outputs = layers.Dense(10, activation="softmax", name="Class_probabilities")(h)
    return keras.Model(inputs, outputs, name=name)


def expected_params(input_shape, hidden_units, n_classes=10):
    m = int(np.prod(input_shape))          # length of the flattened vector
    total = 0
    for n in list(hidden_units) + [n_classes]:
        total += m * n + n                 # weights + biases
        m = n
    return total
```


### Task 3

```python
keras.utils.set_random_seed(42)
mnist_deep = build_dnn(x_mnist_train.shape[1:], [256, 256], name="MNIST_deep")
cifar_deep = build_dnn(x_cifar_train.shape[1:], [256, 256], name="CIFAR_deep")

cifar_deep.summary()
print("mnist_deep parameters:", f"{mnist_deep.count_params():,}")
print("cifar_deep parameters:", f"{cifar_deep.count_params():,}")
```


### Task 4

```python
results = []
runs = [("MNIST_deep", (x_mnist_train, y_mnist_train, x_mnist_val, y_mnist_val), [256, 256]),
        ("CIFAR_shallow", (x_cifar_train, y_cifar_train, x_cifar_val, y_cifar_val), [256]),
        ("CIFAR_deep", (x_cifar_train, y_cifar_train, x_cifar_val, y_cifar_val), [256, 256])]

for name, (xt, yt, xv, yv), hidden in runs:
    keras.utils.set_random_seed(42)
    model = build_dnn(xt.shape[1:], hidden, name=name)
    results.append(train_and_report(name, model, xt, yt, xv, yv))

print(f"{'model':15s} {'params':>10s} {'train_acc':>10s} {'val_acc':>10s}")
for r in results:
    print(f"{r['name']:15s} {r['params']:>10,d} {r['train_acc']:>10.3f} {r['val_acc']:>10.3f}")
```


### Task 4 — Recorded results from the submitted solution notebook

```text
model               params  train_acc    val_acc
MNIST_deep         269,322      0.982      0.973
CIFAR_shallow      789,258      0.402      0.423
CIFAR_deep         855,050      0.417      0.429
```

### Task 5 — Model answers

**5a.** Most parameters sit in `Hidden_1`, which connects all 3,072 flattened inputs to 256 units (3,072 × 256 + 256 = 786,688). The extra `Hidden_2` connects only 256 inputs to 256 units, adding 256 × 256 + 256 = 65,792 parameters (789,258 → 855,050, about +8%). The cost of a Dense layer depends on its input width, and the first layer has by far the widest input.

**5b.** (edited) In the recorded run, MNIST validation accuracy (97.28%) is much higher than CIFAR-10 (42.29% shallow and 42.91% deep). The deep CIFAR-10 model is slightly better than the shallow model in this run. CIFAR-10 contains more varied natural images, and Flatten followed by Dense layers does not explicitly exploit local spatial structure as a convolutional network does.
