# Section 1 — Regression, prediction and learning

*Prepared from the submission of Table 1 members; reviewed for technical accuracy and readability.*

**Core ideas:** weighted-sum prediction; linear regression output; signed error versus squared-error loss; gradients; backpropagation versus parameter updates; learning-rate behavior.

## Question 1.1 — Why doesn't loss calculation change a weight? 

**Question:** During a regression training step, a prediction and loss are calculated. Why are the parameters unchanged at this point? What do backpropagation and the optimizer do next?

**Model answer:** A forward pass evaluates predictions using the current parameters, and a loss function assigns a penalty to the prediction error; neither operation updates weights. Backpropagation applies the chain rule to compute loss gradients. The optimizer then uses them (and an update rule such as `weight_new = weight_old − learning_rate × gradient`) to change trainable parameters. A gradient is local guidance, not a guarantee of a lower loss after every step.


## Question 1.2 — What happens when the learning rate changes?

**Question:** Explain the purpose of the learning rate. Compare a very small and a very large learning rate.

**Model answer:** It scales the parameter update relative to the calculated gradient. Very small values often make progress slow; excessively large values can overshoot, oscillate, or make loss diverge. There is no universal safe value for every problem.


## Question 1.3 — Ordinary derivative versus partial derivative 

**Question:** Why are partial derivatives needed when a model has several independently trainable weights? What remains fixed when computing `∂L/∂w₁`?

**Model answer:** An ordinary derivative describes change with respect to one variable. For a loss depending on multiple parameters, a partial derivative describes the loss sensitivity to one weight while other independent weights are held fixed. The collection of partial derivatives is the gradient. Inputs and targets for the fixed training example are also treated as fixed in the differentiation.


**Optional calculation practice:** For `L(w₁,w₂) = w₁² + 2w₂²`, `∂L/∂w₁ = 2w₁`, since `2w₂²` is constant with respect to `w₁`.

## Question 1.4 — Loss, optimizer and metric are different

**Question:** In `model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mae"])`, what does each component do?

**Model answer:** Adam is an optimizer that uses computed gradients to update parameters; mean squared error (MSE) is the function the model is trained to minimize; mean absolute error (MAE) is a reported performance metric. In this setup, MAE does not itself control the weight updates. Unlike MAE, MSE puts increasing relative emphasis on larger absolute errors because of squaring.

## Question 1.5 — Is one noisy epoch proof of overfitting? 

**Question:** Validation loss rises slightly for one epoch but falls again in the next. Does this establish overfitting?

**Model answer:** Not from one fluctuation. Mini-batch training, validation-set sampling and other variation can produce noisy curves. A sustained pattern in which training loss continues to improve while validation loss worsens is stronger evidence of overfitting or deteriorating generalization. Compare multiple epochs and assess validation behavior.


**Related coding practice (binary-classification example):** Fix a missing bias update in a **binary sigmoid/BCE classifier**. This crosses from regression fundamentals into classification; it is deliberately identified as such, rather than relabeled as regression. See [Bias update in a binary classifier](../part_b_coding/section_01_bias_update.md). The original assertion requiring final loss below `0.45` after 40 updates was wrong: the correct value is around `0.51` for the submitted data. The corrected Markdown guide verifies a decreasing loss and the actual final post-update value.
