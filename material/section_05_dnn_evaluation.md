# Section 5 — DNN training and evaluation

*Prepared from the corrected submission of Table 5 members. Question 5.5 is a separately labeled course-based editorial addition.*

**Core ideas:** softmax; integer vs one-hot targets; matched categorical loss; train/validation/test data; overfitting; early stopping and restoring the best weights. This section uses the **replacement Table 5 submission**.

## Question 5.1 — Interpret training and validation loss 

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 0.82 | 0.88 |
| 2 | 0.61 | 0.66 |
| 3 | 0.47 | 0.54 |
| 4 | 0.36 | **0.49** |
| 5 | 0.28 | 0.52 |
| 6 | 0.22 | 0.59 |
| 7 | 0.18 | 0.68 |

**Question:** (a) Describe both trends. (b) When does overfitting start to become apparent? (c) Explain `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`. (d) Does this ensure the best possible test accuracy?

**Model answer:** (a) Training loss falls continuously; validation loss improves to epoch 4 and then rises. (b) From epoch 5, divergence suggests worsening generalization; by epoch 7 the trend is clear. (c) The callback monitors validation loss, stops after three consecutive non-improving epochs under its usual settings, and restores the weights corresponding to the best observed validation loss (here epoch 4; with this sequence stopping would occur after epoch 7). (d) No: validation-based selection cannot guarantee the best test accuracy, and the test set must remain unused for training and model selection.


## Question 5.2 — Match labels, outputs and loss

**Question:** Each CIFAR-10 image is assigned to exactly one of ten categories. Why are ten softmax outputs appropriate? Show class ID 3 as an integer and a one-hot vector. Which losses match those two formats? Does a larger class ID imply greater importance? Would one-hot targets require sigmoid outputs?

**Model answer:** Softmax assigns ten class probabilities summing to one, appropriate for a single correct class. Class ID 3 is the integer `3` or `[0,0,0,1,0,0,0,0,0,0]`. Integer labels match `sparse_categorical_crossentropy`; one-hot labels match `categorical_crossentropy`. IDs are category indices, not quantities: class 8 is not inherently more important than class 3. Converting labels to one-hot does **not** change the mutually exclusive task and does not require independent sigmoids.

## Question 5.3 — What does ReLU do? 

**Question:** What role do nonlinear activations play in a deep network? For the vector `[-4,2,-1,5,0]`, what does ReLU output? Why is it a common hidden-layer choice?

**Model answer:** Nonlinearity allows stacked layers to represent relationships not reducible to a single affine map. **Optional calculation:** ReLU outputs `[0,2,0,5,0]`, zeroing negatives and leaving positives unchanged. ReLU is simple to compute and generally works well in deep models, though its derivative is zero for negative inputs and poorly configured units can become inactive.

## Question 5.4 — Different jobs for train, validation and test

**Question:** A *hypothetical* 1,000-image dataset is divided into 700 training, 150 validation and 150 test examples. What is each split used for, and why should the test examples not be used to select model settings?

**Model answer:** Training examples contribute to loss gradients and weight updates. Validation examples monitor generalization and inform choices such as early stopping or model selection. Test examples provide a final, comparatively independent estimate after choices are complete. Using test performance to tune settings leaks evaluation information into model development and biases the estimate. These 700/150/150 numbers are illustrative, **not the standard MNIST split**.


## Question 5.5 — Beyond accuracy: interpreting a confusion matrix 

**Question:** A ten-class classifier gets a high overall accuracy, but often mistakes cats for dogs. Which measures or visualizations would help explain that problem, and what do *precision*, *recall*, and *F1-score* indicate?

**Model answer:** A **confusion matrix** shows true classes against predicted classes, making recurring errors identifiable, including the cat→dog confusion. For a chosen class, **precision** asks what fraction of predictions *of that class* are correct; **recall** asks what fraction of actual examples *of that class* were correctly identified. **F1** combines precision and recall using their harmonic mean. Overall accuracy can hide weak performance on particular categories or minority classes. The group included these metrics in its essential-competency list; this follow-up question is editorially added to make that listed competency practisable.

**Related coding practice:** Build an MNIST dense classifier, use the correct train/validation/test split, fit with validation-loss early stopping, and interpret the provided loss plot. See [MNIST classification and early stopping](../part_b_coding/section_05_early_stopping.md). There is no fixed target accuracy, because runs differ.
