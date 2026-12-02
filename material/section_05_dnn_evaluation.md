# Section 5 — DNN training and evaluation

**Core ideas:** softmax; integer vs one-hot targets; matched categorical loss; train/validation/test data; overfitting; early stopping and restoring the best weights.

## Question 5.1 — Interpret training and validation loss

**Question:**

A student trains a dense neural network to classify CIFAR-10 images. The following table shows the training and validation loss after each epoch.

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

a) Describe how the training and validation losses change during training. What does this suggest about the model's learning? (3 marks)

b) From which epoch does the result suggest that the model may be overfitting? Explain your reasoning. (2 marks)

c) Explain how early stopping with monitor="val_loss", patience=3, and restore_best_weights=True can help in this situation. (3 marks)

d) Does early stopping guarantee the best possible test accuracy? Explain why or why not. (2 marks)

**Model answer:**

a) Training loss decreases throughout all seven epochs, meaning the model continues to improve its performance on the training data. Validation loss decreases until epoch 4, then starts increasing. This suggests that the model initially learns patterns that generalise to unseen data, but its generalisation performance may deteriorate as training continues.

b) The results suggest possible overfitting from epoch 5. Training loss continues to decrease, while validation loss increases. This sustained divergence is a sign that the model may be fitting the training data increasingly well without improving its performance on validation data.

c) Early stopping monitors validation loss after each epoch. With patience=3, training can stop after three consecutive epochs without improvement in validation loss. The best validation loss in this example occurs at epoch 4. With restore_best_weights=True, the model restores the weights from the epoch with the best recorded validation loss rather than keeping the weights from the final epoch.

d) No. Early stopping can help reduce unnecessary training and select weights based on validation performance, but it does not guarantee the highest possible test accuracy. The test data is separate and is used for final evaluation. The model may still have limitations caused by its architecture, data, or other factors.

---

## Question 5.2 — Match labels, outputs and loss

**Question:**

A DNN is trained to classify CIFAR-10 images into ten categories. Each image belongs to exactly one category.

The model has ten output neurons with a softmax activation function. The dataset provides integer class labels.

Answer the following:

a) What is the purpose of the ten softmax output neurons? (2 marks)

b) Explain the difference between an integer label and a one-hot encoded label. Use class ID 3 as an example. (2 marks)

c) Which loss function should be used with integer labels? Which loss function should be used with one-hot encoded labels? (2 marks)

d) A student argues that class ID 8 should have more importance than class ID 3 because 8 is a larger number. Explain why this is incorrect. (2 marks)

e) Would changing from integer labels to one-hot labels require changing the ten softmax outputs to sigmoid outputs? Explain. (2 marks)

**Model answer:**

a) The ten softmax outputs represent the probabilities assigned to the ten possible classes. They sum to 1, and the class with the highest probability is selected as the predicted class.

b) An integer label represents the correct class using one number. For example, class ID 3 represents a cat. A one-hot label represents the same class using a vector:

[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

Only the position corresponding to the correct class contains 1.

c) The matching loss functions are:
- Integer labels: sparse_categorical_crossentropy
- One-hot labels: categorical_crossentropy

d) Class IDs are indices used to identify categories, not numerical measurements or importance scores. Class ID 8 does not have greater importance than class ID 3. The loss function uses the ID to select the probability of the correct class.

e) No. Both label representations describe the same single correct class. The model can retain its ten softmax outputs because there are ten mutually exclusive classes. (edited) Sigmoid outputs are appropriate for a multilabel task where several labels can be correct simultaneously.

---

## Question 5.3 — What does ReLU do?

**Question:**

A student uses the ReLU activation function in the hidden layers of a neural network.

The input to the ReLU function is:

[-4, 2, -1, 5, 0]

Answer the following:

a) What is the purpose of an activation function in a neural network? (2 marks)

b) Calculate the output after applying ReLU to the given input. (2 marks)

c) Explain why ReLU is commonly used in hidden layers. (2 marks)

**Model answer:**

a) An activation function introduces non-linearity, allowing the neural network to learn complex patterns.
b) The output is [0, 2, 0, 5, 0]. ReLU converts negative values to zero and keeps positive values unchanged.
c) ReLU is computationally simple and helps neural networks learn non-linear relationships efficiently.

---

## Question 5.4 — Different jobs for train, validation and test

**Question:**

A student trains a neural network to classify images. A hypothetical subset of the MNIST dataset contains 1,000 images, divided as follows: (edited)

Dataset: MNIST img

Number of images

- Training: 700
- Validation: 150
- Testing: 150

Answer the following:

a) What is the purpose of the training dataset? (2 marks)

b) What is the purpose of the validation dataset? (2 marks)

c) What is the purpose of the testing dataset? (2 marks)

d) Why should the testing dataset not be used during training? (2 marks)

**Model answer:**

a) The training dataset is used to teach the model by updating its weights and learning patterns.
b) The validation dataset is used to monitor model performance during training and help select suitable model settings.
c) The testing dataset is used to evaluate the final model's performance on previously unseen data.
d) Using testing data during training can cause data leakage and produce an unreliable estimate of the model's ability to generalize.

---

**Related coding practice:** Build an MNIST dense classifier, use the correct train/validation/test split, fit with validation-loss early stopping, and interpret the provided loss plot. See [MNIST classification and early stopping](./section_05_early_stopping.md). There is no fixed target accuracy, because runs differ.
