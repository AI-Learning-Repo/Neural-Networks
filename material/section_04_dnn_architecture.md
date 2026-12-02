# Section 4 — DNN data and architecture

**Core ideas from the submitted coding task:** MNIST's `28×28` grayscale input; CIFAR-10's `32×32×3` RGB input; tensor shapes, Flatten, fully connected layers, ReLU; reusable model builders; parameter counting.

**Editorial note:** Neither submitted notebook contains separate closed-book questions. Questions 4.1 and 4.2 and their answers below are retained from the existing exam bank, not attributed to the students. The original submitted interpretation questions remain in the coding file.

## Question 4.1 — Why do inputs have different shapes? 

**Question:** Explain `28×28` for one MNIST image and `32×32×3` for one CIFAR-10 image. What does Flatten produce for each? Does Flatten learn parameters?

**Model answer:** MNIST is a 28-row × 28-column grayscale image; its flatten length is 784. CIFAR-10 has 32 rows, 32 columns and three RGB channels; its flatten length is 3072. Flatten changes shape and retains the pixel values; it has **zero trainable parameters**. A batch adds a separate leading example-count axis.

## Question 4.2 — Why use ReLU between dense layers? 

**Question:** Can stacking several Dense layers *without nonlinear activations* represent general nonlinear relationships? What does ReLU add?

**Model answer:** No: compositions of affine transformations remain affine, so simply adding linear Dense layers does not create nonlinear input–output mappings. ReLU applies `max(0,z)` between layers, enabling nonlinear feature combinations.

**Related coding practice:** See [Reusable dense networks](section_04_dense_models.md).
