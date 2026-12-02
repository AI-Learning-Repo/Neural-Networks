# Section 5 — DNN evaluation and generalization

## Essential competencies

Use these competencies to guide your revision of training and evaluation.

| Essential Concept or Skill | Course Location (Theory / Activity section) | Why It Is Essential to Test |
|---|---|---|
| 1. Softmax multi-class classification | Activity 2, Section 6: Categorical labels, softmax, and loss | Students must understand how ten output logits become probabilities and why softmax is suitable for single-label multiclass classification. |
| 2. Integer vs. one-hot labels and loss-function matching | Activity 2, Section 6 | Students must distinguish sparse integer labels from one-hot labels and select the corresponding categorical cross-entropy loss. |
| 3. Training, validation and test datasets | Activity 2, Section 5: Prepare the data and build the dense network | Students must understand the different purposes of the three datasets and why test data must remain separate during model development. |
| 4. Overfitting and generalization | Activity 2, Section 7: Epochs, mini-batches, and model training | Students must interpret training and validation curves and recognize when training performance improves while validation performance deteriorates. |
| 5. Early stopping and restoring best weights | Activity 2, Section 8: Early stopping and generalization | Students must understand how validation loss and patience control training and how restoring the best weights helps select a better-performing model. |
| 6. 	Model evaluation and classification metrics | Activity 2, Sections 9 and Final Summary: Test evaluation and visual interpretation; Evaluating Classification Models Beyond Accuracy | Students must understand why accuracy alone may not describe performance adequately and how precision, recall, F1-score and confusion matrices provide additional information. |

## Question 5.1 — Interpreting training and validation losses

**Question:** A practitioner trains a dense neural network to classify CIFAR-10 images. The following table shows the training and validation loss after each epoch.
| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 0.82 | 0.88 |
| 2 | 0.61 | 0.66 |
| 3 | 0.47 | 0.54 |
| 4 | 0.36 | 0.49 |
| 5 | 0.28 | 0.52 |
| 6 | 0.22 | 0.59 |
| 7 | 0.18 | 0.68 |

Answer the following:

a) Describe how the training and validation losses change during training. What does this suggest about the model's learning?

b) From which epoch does the result suggest that the model may be overfitting? Explain your reasoning.

c) Explain how early stopping with monitor="val_loss", patience=3, and restore_best_weights=True can help in this situation.

d) Does early stopping guarantee the best possible test accuracy? Explain why or why not.

**Model answer:**

a) Training loss decreases throughout all seven epochs, meaning the model continues to improve its performance on the training data. Validation loss decreases until epoch 4, then starts increasing. This suggests that the model initially learns patterns that generalise to unseen data, but its generalisation performance may deteriorate as training continues.

b) The results suggest possible overfitting from epoch 5. Training loss continues to decrease, while validation loss increases. This sustained divergence is a sign that the model may be fitting the training data increasingly well without improving its performance on validation data.

c) Early stopping monitors validation loss after each epoch. With patience=3, assuming the default minimum improvement of zero and no other stopping condition, training stops at epoch 7 after three consecutive epochs without improvement in validation loss. The best validation loss in this example occurs at epoch 4. With restore_best_weights=True, the model restores the weights from the epoch with the best recorded validation loss rather than keeping the weights from the final epoch.

d) No. Early stopping can help reduce unnecessary training and select weights based on validation performance, but it does not guarantee the highest possible test accuracy. The test data is separate and is used for final evaluation. The model may still have limitations caused by its architecture, data, or other factors.

## Question 5.2 — Softmax, label encoding and loss functions

**Question:** A DNN is trained to classify CIFAR-10 images into ten categories. Each image belongs to exactly one category.

The model has ten output neurons with a softmax activation function. The dataset provides integer class labels.

Answer the following:

a) What is the purpose of the ten softmax output neurons?

b) Explain the difference between an integer label and a one-hot encoded label. Use class ID 3 as an example.

c) Which Keras categorical cross-entropy variant is appropriate for integer labels, and which for one-hot labels?

d) Someone argues that class ID 8 should have more importance than class ID 3 because 8 is a larger number. Explain why this is incorrect.

e) Would changing from integer labels to one-hot labels require changing the ten softmax outputs to sigmoid outputs? Explain.

**Model answer:**

a) The ten softmax outputs represent the probabilities assigned to the ten possible classes. They sum to 1, and the class with the highest probability is selected as the predicted class.

b) An integer label represents the correct class using one number. For example, class ID 3 identifies the fourth class using zero-based indexing. A one-hot label represents the same class using a vector:

$[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]$

Only the position corresponding to the correct class contains 1.

c) The matching loss functions are:

- Integer labels: sparse_categorical_crossentropy
- One-hot labels: categorical_crossentropy

d) Class IDs are indices used to identify categories, not numerical measurements or importance scores. Class ID 8 does not have greater importance than class ID 3. For sparse categorical cross-entropy, the loss uses the ID to select the predicted probability of the correct class.

e) No. Both label representations describe the same single correct class. The model can still use ten softmax outputs because there are ten mutually exclusive classes. Independent sigmoid outputs are appropriate for a multilabel task where several labels can be correct simultaneously.

## Question 5.3 — Training, validation and test datasets

**Question:** A practitioner trains a neural network to classify images. The dataset contains 1,000 images, divided as follows:

The images are from MNIST.

| Dataset | Number of images |
|---|---:|
| Training | 700 |
| Validation | 150 |
| Test | 150 |

Answer the following:

a) What is the purpose of the training dataset?

b) What is the purpose of the validation dataset?

c) What is the purpose of the testing dataset?

d) Why should the testing dataset not be used during training?

**Model answer:**

a) The training dataset is used to teach the model by updating its weights and learning patterns.
b) The validation dataset is used to monitor model performance during training and help select suitable model settings.
c) The testing dataset is used to evaluate the final model's performance on previously unseen data.
d) Using testing data during training can cause data leakage and produce an unreliable estimate of the model's ability to generalize.

## Question 5.4 — Is one noisy epoch proof of overfitting?

**Question:** Why is one noisy epoch not enough to prove overfitting?

**Model Answer:** Validation loss can go up and down a little from epoch to epoch because of changes in the model parameters during training, including those caused by random mini-batches. One noisy epoch is not sufficient evidence of overfitting; a sustained trend where training loss keeps falling while validation loss keeps rising is a common sign of overfitting.

**Curriculum Reference:** Week 3 "Overfitting and Regularization" slides; Week 3 theory.md; Week 1 Activity 3–4 (Keras regression training curves)

**Related coding practice:** [MNIST classification and early stopping](section_05_early_stopping.md).
