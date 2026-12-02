# Exam practice bank

These questions and coding exercises were prepared during the exam-design workshop. As different groups prepared their questions independently, some questions overlap in content. The questions have been reviewed and revised for clarity and technical accuracy.

The bank is organized into **eight thematic sections** and contains **40 closed-book practice questions** (including multi-part questions) and **six worked coding exercises**.

The final exams will draw on selected concepts and question types from this bank, potentially with modified examples, datasets, parameter values or wording. The practice questions are not guaranteed to appear in their original form.

Focus on understanding the underlying concepts and applying your knowledge rather than memorizing the model answers.

Plots are optional throughout the coding exercises. Model answers and worked solutions are included for self-study; try each task before consulting them. In coding guides, complete or replace the TODO cells before running their checks.

## Part A — Closed-book questions by section

| Section | Topic | Prepared by | Questions and answers |
|---|---|---|---|
| **1** | Regression, prediction and learning | Members of Table 1 | [Section 1](./section_01_regression_learning.md) |
| **2** | Binary classification | Members of Table 2 | [Section 2](./section_02_binary_classification.md) |
| **3** | Optimization and parameter updates | Members of Tables 1 and 3 | [Section 3](./section_03_optimization.md) |
| **4** | DNN data and architecture | Members of Table 5 | [Section 4](./section_04_dense_models.md#question-41--relu-activation) |
| **5** | DNN training and evaluation | Members of Tables 1 and 5 | [Section 5](./section_05_dnn_evaluation.md) |
| **6** | CNN feature extraction | Members of Table 6 | [Section 6](./section_06_cnn_features.md) |
| **7** | CNN spatial operations | Members of Table 7 | [Section 7](./section_07_cnn_spatial.md) |
| **8** | Complete CNN pipeline | Members of Table 8 | [Section 8](./section_08_cnn_pipeline.md) |

Section numbers follow the semester topics, so contributions from one workshop table may appear in more than one section.

## Part B — Coding practice by section

| Section | Task | Prepared by | Worked coding guide |
|---|---|---|---|
| **2** | Bias update in a binary classifier | Members of Table 1 | [Section 2 coding practice](./section_02_bias_update.md) |
| **3** | Full-batch and mini-batch optimization | Members of Table 3 | [Section 3 coding practice](./section_03_batch_size.md) |
| **4** | Reusable dense networks | Members of Table 4 | [Section 4 coding practice](./section_04_dense_models.md) |
| **5** | MNIST classification and early stopping | Members of Table 5 | [Section 5 coding practice](./section_05_early_stopping.md) |
| **6** | Inspecting CNN feature maps | Members of Table 6 | [Section 6 coding practice](./section_06_feature_maps.md) |
| **7** | Padding, stride and pooling | Members of Table 7 | [Section 7 coding practice](./section_07_padding_stride.md) |

## Important technical clarifications

- **Optimization:** A forward pass and loss calculation do not update weights. Backpropagation computes gradients; an optimizer applies updates using the gradients.
- **Classification:** A binary logit equals `ln(p/(1-p))`, not `ln(p)`. Sigmoid and softmax serve different classification settings.
- **Flatten:** Values are rearranged, not discarded; Flatten has no trainable parameters. Keras Dense can also process higher-rank tensors, although Flatten is the intended operation in these whole-image classifier examples.
- **Pooling:** Max pooling may provide limited tolerance to shifts but does not guarantee translation invariance.
- **Generalization:** A large difference between training and validation performance indicates a possible generalization problem, not proof of one particular memorization mechanism.
- **CNN shapes:** Changing only the first convolution from `VALID` to `SAME` leaves the final tensor at `6×6×32` in the supplied architecture. Changing both convolutions to `SAME` yields `7×7×32` with the specified pooling layers.

