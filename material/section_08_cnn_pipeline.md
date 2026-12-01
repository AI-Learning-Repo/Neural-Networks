# Section 8 — Complete CNN pipeline

*Prepared from the submission of Table 8 members; related short questions have been combined.*

**Core ideas:** Conv → Pool → Flatten → Dense → Softmax; layer purposes; shapes; overfitting diagnosis. The original nine short prompts are grouped into three better-connected questions.

## Question 8.1 — Explain the architecture 

**Question:** Consider this image classifier (the drawing is a **layer-level** summary, not every neuron):

```text
Input: (28, 28, 1)
   ↓
Conv2D(32, 3×3, padding="valid", activation="relu", strides=1)
   ↓
MaxPooling2D(2×2, strides=2, padding="valid")
   ↓
Flatten
   ↓
Dense(128, activation="relu")
   ↓
Dense(10, activation="softmax")
```

Describe what each operation contributes. Why are there **ten** final outputs? Does a CNN always have to use exactly this layer order?

**Model answer:** Input holds one grayscale image. Convolution learns local spatial features with shared filters; ReLU introduces nonlinearity. Max pooling reduces height/width by retaining the maximum in each local window. Flatten rearranges the 3D feature maps to a feature vector for a whole-image Dense classification head. Dense(128) combines the resulting features; the ten softmax units represent ten mutually exclusive classes, with probabilities summing to one. This is a common design, not the only valid CNN architecture: convolution blocks, pooling locations and classifier heads may differ.

## Question 8.2 — Interpret `model.summary()` shapes 

**Question:** A CNN summary reports Conv2D `(26,26,32)` → MaxPooling `(13,13,32)` → Flatten `(5408,)` → Dense `(128,)` → Dense `(10,)`. What does `5408` mean? Does Flatten learn trainable parameters?

**Model answer:** The pooling stage has 13×13 spatial positions for each of 32 feature channels. Flatten reshapes `13×13×32=5408` values into a vector and learns **no parameters**. The first Dense layer's trainable weights are associated with the flattened features. For a batch, the flattened tensor has shape `(batch_size,5408)`.

**Clarification:** Keras Dense can also process higher-rank tensors, applying to the final axis. In this **whole-image classifier design**, Flatten intentionally combines the spatial axes before the Dense head. Saying *all* Dense layers require rank-1 input is incorrect.

## Question 8.3 — Diagnose a generalization gap 

**Question:** A CNN reaches 99% training accuracy and 65% validation accuracy. What does this suggest? State one sensible next check or action.

**Model answer:** The large gap suggests poor generalization and potential overfitting: performance is much stronger on training examples than on held-out validation examples. It does **not** by itself prove a particular memorization mechanism. Check for train/validation preprocessing consistency and class balance, inspect validation loss and mistakes, or apply early stopping / reduce unnecessary complexity. Other regularization options may be appropriate if they were covered.

**Related coding practice:** No separate coding challenge was submitted for Section 8. Diagram-to-CNN implementation is covered in the course activities.
