# Section 3 — Optimization and parameter updates

*Prepared from the submission of Table 3 members; the resubmitted file matches the earlier submission.*

**Core ideas:** optimizer versus backprop; direction of updates; learning rate diagnostics; full batch, mini-batch, SGD; epoch versus training step.

## Question 3.1 — Read a gradient table 

Two weights have current values `w₁=1.0`, `w₂=1.0`, derivatives `∂L/∂w₁=+2.0`, `∂L/∂w₂=−3.0`, and learning rate `0.1`.

**Question:** What did backpropagation compute? What does the optimizer do with the gradients? Why subtract the gradient? Optionally calculate the next two weights.

**Model answer:** Backpropagation produces gradients; the optimizer changes weights in the negative-gradient direction, which is locally downhill for the loss. **Optional arithmetic:** `w₁,new=1−0.1×2=0.8`, `w₂,new=1−0.1×(−3)=1.3`. Both values must be computed from the same old parameter state. No general guarantee of loss reduction is made for an arbitrarily large step.

## Question 3.2 — Diagnose three learning curves (conceptual)

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
|---|---:|---:|---:|---:|---:|
| A | 10.0 | 9.8 | 9.6 | 9.4 | 9.2 |
| B | 10.0 | 4.5 | 1.8 | 0.6 | 0.2 |
| C | 10.0 | 28.0 | 95.0 | 410.0 | `NaN` |

**Question:** Match the following learning rates to A/B/C: `0.0001`, `0.05`, `2.0`. Explain the patterns. What is a sensible first adjustment for C?

**Model answer:** A most plausibly uses `0.0001` (tiny updates and slow progress), B `0.05` (rapid, stable decrease), and C `2.0` (overshoot or numerical instability and diverging loss). For C, reduce the learning rate and verify that loss becomes finite and decreases consistently. This is an interpretation of illustrative curves, not a universal mapping for every dataset.

**Related coding practice:** Compare a full batch of 320 examples with mini-batches of 32 for 10 epochs using SGD. The *step-count* prediction is exact: 10 versus 100 updates. Whether one run attains a specific MSE depends on its data, random order and runtime. See [Full-batch and mini-batch optimization](../part_b_coding/section_03_batch_size.md).
