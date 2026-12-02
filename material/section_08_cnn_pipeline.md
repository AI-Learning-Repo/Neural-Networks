# Section 8 — Complete CNN pipeline

**Core ideas:** Conv → Pool → Flatten → Dense → Softmax; layer purposes; shapes; overfitting diagnosis.

## Question 8.1 — What is the order of layers in a basic CNN classifier?

**Question:** What is the order of layers in a basic CNN classifier?

**Model answer:** Conv2D(ReLU) → MaxPooling2D → Flatten → Dense(ReLU) → Dense(Softmax) is one common order in a basic CNN classifier, not a mandatory order for every CNN.

## Question 8.2 — What is the purpose of Flatten before the Dense layer in this CNN classifier?

**Question:** What is the purpose of Flatten before the Dense layer in this CNN classifier?

**Model answer:** For this whole-image classifier, Flatten turns the 3D feature maps into one long vector per image. Dense layers can also accept higher-rank inputs and operate along the last axis, so they do not always require a 1D vector.

## Question 8.3 — What does the Softmax layer output?

**Question:** What does the Softmax layer output?

**Model answer:** One probability per class. The values are between 0 and 1 and sum to 1.

## Question 8.4 — How many neurons should the final Dense layer of a standard softmax classifier have in a 10-class problem?

**Question:** How many neurons should the final Dense layer of a standard softmax classifier have in a 10-class problem?

**Model answer:** Ten, one per class.

## Question 8.5 — What is the purpose of a pooling layer?

**Question:** What is the purpose of a pooling layer?

**Model answer:** Max pooling selects the maximum activation within each pooling window. When configured to downsample, such as with a $2\times 2$ window and stride 2, it reduces spatial dimensions and the computational cost of subsequent layers. It gives limited local shift tolerance, not guaranteed translation invariance. Average pooling instead computes the average within each window.

## Question 8.6 — Name one way to reduce overfitting in a CNN.

**Question:** Name one way to reduce overfitting in a CNN.

**Model answer:** Use dropout, data augmentation, early stopping or a smaller model.

## Question 8.7 — Reading Network Diagram

**Question:** Given the CNN architecture below:
```text
Input (28×28×1)
    ↓
Conv2D(32, 3×3, activation="relu")
    ↓
MaxPooling2D(2×2)
    ↓
Flatten
    ↓
Dense(128, activation="relu")
    ↓
Dense(10, activation="softmax")
```

ReLU activations are shown in the convolution and hidden Dense layers; the final Dense layer and its softmax activation are shown together.

Explain the role of each layer in the classification pipeline.

**Model answer:**

- Input: Receives the image.
- Conv2D: Extracts local features such as edges and shapes.
- MaxPooling2D: Reduces spatial dimensions and computational cost.
- Flatten: Converts feature maps into a 1D vector.
- Dense(128): Learns high-level feature combinations.
- Dense(10, activation="softmax"): Produces probabilities for the 10 classes.

## Question 8.8 — Interpreting model.summary()

**Question:** A CNN produces the following summary (per-image shapes, omitting the batch dimension):
```text
Layer                Output Shape
================================
Conv2D               (26,26,32)
MaxPooling2D         (13,13,32)
Flatten              (5408)
Dense                (128)
Dense                (10)
```
Why does the Flatten layer produce 5408 features?

**Model answer:**

Before Flatten:
$13\times 13\times 32$
Flatten converts all values into a single vector:
$13\times 13\times 32 = 5408$
Therefore, the Dense layer receives a vector of length 5408.

## Question 8.9 — Training Verification

**Question:** A CNN shows the following results after training:
```text
Training Accuracy   = 99%
Validation Accuracy = 65%
```
What problem does this indicate and why?

**Model answer:**

The results suggest overfitting.
Reason:

- The model performs extremely well on the training data.
- Performance drops significantly on unseen validation data.
- This suggests the model has not learned sufficiently generalizable patterns; the accuracy gap alone does not prove that it has memorized training examples.
Possible solutions:

- Data augmentation
- Dropout
- Early stopping
- More training data

**Related coding practice:** Practise building and inspecting a complete CNN with [Inspecting CNN feature maps](section_06_feature_maps.md), and compare architecture shapes with [Padding, stride and pooling](section_07_padding_stride.md).
