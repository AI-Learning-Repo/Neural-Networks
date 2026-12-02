# Section 3 — Optimization and parameter updates

**Core ideas:** optimizer versus backprop; direction of updates; learning rate diagnostics; full batch, mini-batch, SGD; epoch versus training step.

## Question 3.1 — Read a gradient table

A neural network is trained with gradient descent using a learning rate of $\eta = 0.1$. After one forward pass and backpropagation, the partial derivatives for two weights are:

| Weight | Current Value ($w_{\text{old}}$) | Partial Derivative ($\frac{\partial L}{\partial w}$) |
|---|---:|---:|
| $w_1$ | $1.0$ | $+2.0$ |
| $w_2$ | $1.0$ | $-3.0$ |

1. In one sentence each, state the job of **backpropagation** and the job of the **optimizer** during a training step.
2. Using the update rule $w_{\text{new}} = w_{\text{old}} - \eta \frac{\partial L}{\partial w}$, calculate the new values of $w_1$ and $w_2$.
3. Why does gradient descent **subtract** the partial derivative instead of adding it?

**Model answer:** Backpropagation produces gradients; the optimizer changes weights in the negative-gradient direction, which is locally downhill for the loss. **Arithmetic:** `w₁,new=1−0.1×2=0.8`, `w₂,new=1−0.1×(−3)=1.3`. Both values must be computed from the same old parameter state. No general guarantee of loss reduction is made for an arbitrarily large step.

## Question 3.2 — Diagnose three learning curves (conceptual)

Three identical models are trained on the same regression dataset for 5 epochs using three different learning rates: $\eta = 0.0001$, $\eta = 0.05$, and $\eta = 2.0$. The table below shows each model's training loss (MSE) after every epoch:

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
|---|---:|---:|---:|---:|---:|
| **Model A** | $10.0$ | $9.8$ | $9.6$ | $9.4$ | $9.2$ |
| **Model B** | $10.0$ | $4.5$ | $1.8$ | $0.6$ | $0.2$ |
| **Model C** | $10.0$ | $28.0$ | $95.0$ | $410.0$ | `NaN` |

1. Match **Model A**, **Model B**, and **Model C** to the most plausible learning rates ($\eta = 0.0001$, $\eta = 0.05$, $\eta = 2.0$). (edited)
2. Briefly explain what is happening during optimization in **Model A** and **Model C**.
3. If you were training **Model C** in practice, what single hyperparameter change would you make first, and how would you know it worked?

**Model answer:** A most plausibly uses `0.0001` (tiny updates and slow progress), B `0.05` (rapid, stable decrease), and C `2.0` (overshoot or numerical instability and diverging loss). For C, reduce the learning rate and verify that loss becomes finite and decreases consistently. This is an interpretation of illustrative curves, not a universal mapping for every dataset.

**Related coding practice:** Compare a full batch of 320 examples with mini-batches of 32 for 10 epochs using SGD. The *step-count* prediction is exact: 10 versus 100 updates. Whether one run attains a specific MSE depends on its data, random order and runtime. See [Full-batch and mini-batch optimization](../part_b_coding/section_03_batch_size.md).
