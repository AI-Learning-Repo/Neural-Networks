# Section 1 — Regression, prediction and learning

**Core ideas:** weighted-sum prediction; linear regression output; signed error versus squared-error loss; gradients; backpropagation versus parameter updates; learning-rate behavior.


## Question 1.1 — Why doesn’t loss calculation change a weight?

**Question:** Why does calculating the loss not change the parameters? Which operation actually updates the weights?

**Model Answer:** The loss only measures how wrong the prediction is, and backpropagation only calculates the gradients; the weights are changed by the gradient descent update step, w_new = w_old − η × ∂L/∂w.

**Curriculum Reference:** Week 2 Demo 1 2–4 ("Key distinction"); Week 2 Theory 2.3–2.5

## Question 1.2 — What does the optimizer do?

**Question:** What does the optimizer do?

**Model Answer:** The optimizer uses the gradients from backpropagation to update the weights, using an update rule intended to lower the loss, with the learning rate controlling the update size (a single update is not guaranteed to lower the loss), for example SGD (edited): w_new = w_old − η × ∂L/∂w.

**Curriculum Reference:** Week 2 Demo 1 4 ("Key distinction"); Week 2 Theory 2.5–2.7; Week 2 theory2.md 3

## Question 1.3 — What happens when the learning rate changes?

**Question:** Why is the learning rate needed? What happens if it is too small or too large?

**Model Answer:** The gradient gives the direction of steepest local increase and its magnitude; the learning rate scales the step in gradient descent. Too small can make training very slow, and too large can overshoot the minimum so the loss jumps around or grows (diverges). (edited)

**Curriculum Reference:** Week 2 Theory 2.7; Week 2 Demo 1 8; Week 2 Activity 1 8

## Question 1.4 — Ordinary derivative versus partial derivative

**Question:** What is the difference between an ordinary derivative and a partial derivative? (edited)

**Model Answer:** An ordinary derivative measures how a function changes with respect to its single independent variable, while a partial derivative measures how it changes with respect to one variable while all the other variables are held constant; with many weights, the partial derivatives together form the gradient. (edited)

**Curriculum Reference:** Week 2 Theory 3.3; Week 2 Activity 1 3; Week 2 Demo 1 3 ("Terminology note")

## Question 1.5 — Partial derivatives of the loss

**Question:** When we take a partial derivative of the loss with respect to one weight, why are the derivatives of terms that do not depend on that weight zero? (edited)

**Model Answer:** A partial derivative changes only that one weight, so all other weights are constants, and the derivative of a constant is zero (e.g. for L = w₁² + 2w₂², ∂L/∂w₁ = 2w₁ because 2w₂² does not change when w₁ changes).

**Curriculum Reference:** Week 2 Theory 3.3; Week 2 Activity 1 3; Week 2 calculus_review.md

## Question 1.6 — Loss, optimizer and metric are different

**Question:** In `model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])`, what do Adam, MSE and MAE each do?

**Model Answer:** Adam is the optimizer that uses the gradients to update the weights; MSE is the loss the optimizer attempts to minimize, and squaring makes large errors count more; MAE is a metric that reports the average absolute error in the target's units and, in this configuration, is not used to update the weights. (edited)

**Curriculum Reference:** Week 1 Activity 3 (MLP Regression with Keras); Week 2 Theory 2.3, 2.5; Week 2 Demo 1 4

## Question 1.7 — Is one noisy epoch proof of overfitting?

**Question:** Why is one noisy epoch not enough to prove overfitting?

**Model Answer:** Validation loss can go up and down a little from epoch to epoch because of changes in the model parameters during training, including those caused by random mini-batches. One noisy epoch is not sufficient evidence of overfitting; a sustained trend where training loss keeps falling while validation loss keeps rising is a common sign of overfitting. (edited)

**Curriculum Reference:** Week 3 "Overfitting and Regularization" slides; Week 3 theory.md; Week 1 Activity 3–4 (Keras regression training curves)

**Related coding practice:** [Bias update in a binary classifier](section_01_bias_update.md).
