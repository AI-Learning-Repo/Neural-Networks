# Section 3 — Optimization and parameter updates

**Core ideas:** optimizer versus backprop; direction of updates; learning rate diagnostics; full batch, mini-batch, SGD; epoch versus training step.

## Essential competencies

Use these competencies to guide your revision of optimization.

| Essential concept or skill | Course location | Why it is essential to test |
|---|---|---|
| Backpropagation | Week 2 theory | Computes the gradients. |
| Gradient descent | Week 2 theory | Changes parameters using gradients. |
| Learning rate | Week 2 theory | Controls the update step size. |

## Question 3.1 — Read a gradient table

A neural network is trained with gradient descent using a learning rate of $\eta = 0.1$. After one forward pass and backpropagation, the partial derivatives for two weights are:

| Weight | Current Value ($w_{\text{old}}$) | Partial Derivative ($\frac{\partial L}{\partial w}$) |
|---|---:|---:|
| $w_1$ | $1.0$ | $+2.0$ |
| $w_2$ | $1.0$ | $-3.0$ |

1. In one sentence each, state the job of **backpropagation** and the job of the **optimizer** during a training step.
2. Using the update rule $w_{\text{new}} = w_{\text{old}} - \eta \frac{\partial L}{\partial w}$, calculate the new values of $w_1$ and $w_2$.
3. Why does gradient descent **subtract** the partial derivative instead of adding it?

**Model answer:** Backpropagation produces gradients; the optimizer changes weights in the negative-gradient direction, which is locally downhill for the loss. **Arithmetic:** $w_{1,\mathrm{new}}=1-0.1\times2=0.8$, $w_{2,\mathrm{new}}=1-0.1\times(-3)=1.3$. Both values must be computed from the same old parameter state. No general guarantee of loss reduction is made for an arbitrarily large step.

## Question 3.2 — Diagnose three learning curves (conceptual)

Three identical models are trained on the same regression dataset for 5 epochs using three different learning rates: $\eta = 0.0001$, $\eta = 0.05$, and $\eta = 2.0$. The table below shows each model's training loss (MSE) after every epoch:

| Model | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
|---|---:|---:|---:|---:|---:|
| **Model A** | $10.0$ | $9.8$ | $9.6$ | $9.4$ | $9.2$ |
| **Model B** | $10.0$ | $4.5$ | $1.8$ | $0.6$ | $0.2$ |
| **Model C** | $10.0$ | $28.0$ | $95.0$ | $410.0$ | `NaN` |

1. Match **Model A**, **Model B**, and **Model C** to the most plausible learning rates ($\eta = 0.0001$, $\eta = 0.05$, $\eta = 2.0$).
2. Briefly explain what is happening during optimization in **Model A** and **Model C**.
3. If you were training **Model C** in practice, what single hyperparameter change would you make first, and how would you know it worked?

**Model answer:** A most plausibly uses `0.0001` (tiny updates and slow progress), B `0.05` (rapid, stable decrease), and C `2.0` (overshoot or numerical instability and diverging loss). For C, reduce the learning rate and verify that loss becomes finite and decreases consistently. This is an interpretation of illustrative curves, not a universal mapping for every dataset.

## Question 3.3 — Why doesn’t loss calculation change a weight?

**Question:** Why does calculating the loss not change the parameters? Which operation actually updates the weights?

**Model Answer:** The loss only measures how wrong the prediction is, and backpropagation only calculates the gradients; the weights are changed by the gradient descent update step, $w_{\mathrm{new}}=w_{\mathrm{old}}-\eta\frac{\partial L}{\partial w}$.

**Curriculum Reference:** Week 2 Demo 1 2–4 ("Key distinction"); Week 2 Theory 2.3–2.5

## Question 3.4 — What does the optimizer do?

**Question:** What does the optimizer do?

**Model Answer:** The optimizer uses the gradients from backpropagation to update the weights, using an update rule intended to lower the loss, with the learning rate controlling the update size (a single update is not guaranteed to lower the loss), for example SGD: $w_{\mathrm{new}}=w_{\mathrm{old}}-\eta\frac{\partial L}{\partial w}$.

**Curriculum Reference:** Week 2 Demo 1 4 ("Key distinction"); Week 2 Theory 2.5–2.7; Week 2 theory2.md 3

## Question 3.5 — What happens when the learning rate changes?

**Question:** Why is the learning rate needed? What happens if it is too small or too large?

**Model Answer:** The gradient gives the direction of steepest local increase and its magnitude; the learning rate scales the step in gradient descent. Too small can make training very slow, and too large can overshoot the minimum so the loss jumps around or grows (diverges).

**Curriculum Reference:** Week 2 Theory 2.7; Week 2 Demo 1 8; Week 2 Activity 1 8

## Question 3.6 — Ordinary derivative versus partial derivative

**Question:** What is the difference between an ordinary derivative and a partial derivative?

**Model Answer:** An ordinary derivative measures how a function changes with respect to its single independent variable, while a partial derivative measures how it changes with respect to one variable while all the other variables are held constant; with many weights, the partial derivatives together form the gradient.

**Curriculum Reference:** Week 2 Theory 3.3; Week 2 Activity 1 3; Week 2 Demo 1 3 ("Terminology note")

## Question 3.7 — Partial derivatives of the loss

**Question:** When we take a partial derivative of the loss with respect to one weight, why are the derivatives of terms that do not depend on that weight zero?

**Model Answer:** A partial derivative changes only that one weight, so all other weights are constants, and the derivative of a constant is zero (e.g. for $L=w_1^2+2w_2^2$, $\frac{\partial L}{\partial w_1}=2w_1$ because $2w_2^2$ does not change when $w_1$ changes).

**Curriculum Reference:** Week 2 Theory 3.3; Week 2 Activity 1 3; Week 2 calculus_review.md

**Related coding practice:** Compare a full batch of 320 examples with mini-batches of 32 for 10 epochs using SGD. The *step-count* prediction is exact: 10 versus 100 updates. Whether one run attains a specific MSE depends on its data, random order and runtime. See [Full-batch and mini-batch optimization](section_03_batch_size.md).
