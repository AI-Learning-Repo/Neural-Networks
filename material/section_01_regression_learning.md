# Section 1 — Regression: predictions and loss

**Core ideas:** forward passes, regression losses, and the distinction between loss and reported metrics.

## Essential competencies

Use these competencies to guide your revision of predictions and loss.

| Essential concept or skill | Course location | Why it is essential to test |
|---|---|---|
| Forward pass | Week 2 theory | Every prediction starts with a forward pass. |
| Loss calculation | Week 2 theory | Measures prediction error during training. |

## Question 1.1 — Loss, optimizer and metric are different

**Question:** In `model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])`, what do Adam, MSE and MAE each do?

**Model Answer:** Adam is the optimizer that uses the gradients to update the weights; MSE is the loss the optimizer attempts to minimize, and squaring makes large errors count more; MAE is a metric that reports the average absolute error in the target's units and, in this configuration, is not used to update the weights.

**Curriculum Reference:** Week 1 Activity 3 (MLP Regression with Keras); Week 2 Theory 2.3, 2.5; Week 2 Demo 1 4

