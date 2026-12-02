# Section 3 — Full-batch and mini-batch optimization

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

### Problem Statement: Comparing Full-Batch vs. Mini-Batch Gradient Descent
Using the provided 1D regression dataset ($N = 320$, true line $y = 2x + 1$) and single-neuron Keras model, compare **Full-Batch GD** (`batch_size = 320`) against **Mini-Batch GD** (`batch_size = 32`) when both train for **10 epochs** with `SGD(learning_rate=0.05)`.

**Your tasks:**

1. Train two fresh models (one with `batch_size = 320`, one with `batch_size = 32`) for `10` epochs.
2. Print each model's final MSE, learned `(w, b)`, and total update steps (`model.optimizer.iterations.numpy()`).
3. Verify with `assert` statements that Full-Batch runs **10 steps** while Mini-Batch runs **100 steps** and reaches a much lower MSE.
4. Write a 1–2 sentence explanation of the result. Optionally plot both models' training MSE versus epoch (plot not part of assessment).

### Expected Notebook Deliverables

1. Printed output for both runs showing `batch_size`, `steps`, `final_mse`, `w`, and `b`.
2. Passing `assert` verification output confirming `10` vs. `100` steps and accurate recovery of $w \approx 2.0, b \approx 1.0$ by the mini-batch run.
3. Optional labeled plot showing both training MSE curves across the 10 epochs (plot not part of assessment).
4. A 1–2 sentence Markdown explanation answering the interpretation prompt.

### Starter Code / Data Provided

```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Simple synthetic dataset (N = 320, standardized x)
np.random.seed(42)
N = 320
x_raw = np.random.randn(N, 1).astype(np.float32)
x = (x_raw - x_raw.mean()) / x_raw.std()
y = 2.0 * x + 1.0 + 0.05 * np.random.randn(N, 1).astype(np.float32)

def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(
            1,
            kernel_initializer="zeros",
            bias_initializer="zeros"
        )
    ])

# TODO:
# 1. Train one model with batch_size=320 and one with batch_size=32
#    (both for epochs=10 using SGD(learning_rate=0.05) and loss="mse").
# 2. Print final MSE, learned w and b, and total optimizer steps for both runs.
# 3. Verify step counts (10 vs 100) and convergence with assertions.
# 4. Explain the results; optionally plot training MSE (plot not part of assessment).
```

### Reference Solution

```python
EPOCHS = 10
LR = 0.05

def run_experiment(batch_size):
    tf.keras.utils.set_random_seed(42)
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=LR), loss="mse")
    history = model.fit(x, y, epochs=EPOCHS, batch_size=batch_size, verbose=0)
    w, b = model.layers[0].get_weights()
    steps = int(model.optimizer.iterations.numpy())
    return {
        "losses": history.history["loss"],
        "final_mse": float(model.evaluate(x, y, verbose=0)),
        "w": float(w[0, 0]),
        "b": float(b[0]),
        "steps": steps,
    }

full_res = run_experiment(batch_size=320)
mini_res = run_experiment(batch_size=32)

print(f"Full-Batch (B=320): steps={full_res['steps']}, MSE={full_res['final_mse']:.4f}, w={full_res['w']:.3f}, b={full_res['b']:.3f}")
print(f"Mini-Batch (B=32):  steps={mini_res['steps']}, MSE={mini_res['final_mse']:.4f}, w={mini_res['w']:.3f}, b={mini_res['b']:.3f}")

# Verification assertions
assert full_res["steps"] == 10, f"Expected 10 steps, got {full_res['steps']}"
assert mini_res["steps"] == 100, f"Expected 100 steps, got {mini_res['steps']}"
assert full_res["final_mse"] > 0.3, "Full-Batch should still be under-converged after 10 steps"
assert mini_res["final_mse"] < 0.05, "Mini-Batch should converge near the noise floor"
assert abs(mini_res["w"] - 2.0) < 0.1 and abs(mini_res["b"] - 1.0) < 0.1
print("All verification checks passed!")

# Optional plot comparison (plot not part of assessment)
plt.figure(figsize=(7.5, 4))
plt.plot(range(1, EPOCHS + 1), full_res["losses"], marker="o", label="Full-Batch (B=320, 10 steps)")
plt.plot(range(1, EPOCHS + 1), mini_res["losses"], marker="s", label="Mini-Batch (B=32, 100 steps)")
plt.xlabel("Epoch")
plt.ylabel("Training MSE")
plt.title("Full-Batch vs. Mini-Batch SGD Over 10 Epochs")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

## Interpretation prompt

In 1–2 sentences, explain why the mini-batch model makes more progress over ten epochs in this experiment. Relate your explanation to the update counts, and state whether this proves that mini-batches always perform better.

The training loss recorded during an epoch aggregates batch losses as parameters change. The final MSE is evaluated separately with the final model parameters.

**Model answer:** For 320 observations, $\lceil320/320\rceil=1$ and $\lceil320/32\rceil=10$ updates per epoch, giving 10 and 100 steps over ten epochs. The mini-batch model may approach the true coefficients faster *in epochs* here because it updates ten times more often. This is not a universal proof that mini-batches always win in time or final accuracy.

The MSE and coefficient assertions are specific to this dataset and training setup, not general guarantees for batch sizes.
