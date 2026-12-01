# Section 6 — CNN feature extraction

**Core ideas:** why convolution helps with images; local receptive fields and weight sharing; signed feature maps; ReLU before/after; learned versus hand-designed filters; one filter spans **all** input channels.

## Question 6.1 — Dense versus convolution on RGB input 

Consider `28×28×3` RGB images with two possible first layers: (D) `Flatten → Dense(32)` with **75,296** parameters and (C) `Conv2D(32, kernel_size=(2,2), strides=1, padding="valid")`.

**Question:** (a) Does Flatten destroy pixel information? (b) **arithmetic:** Count Conv2D parameters. (c) Interpret kernel shape `(2,2,3,32)`. (d) A proposed explanation claims each of the 32 filters makes three output maps, one per RGB channel, each with a separate bias; correct the errors and state the output shape. (e) Does a lower parameter count eliminate overfitting? (f) If the same edge moves within the valid receptive area, can the same filter respond?

**Model answer:** (a) Flatten rearranges 2352 values, without deleting their values, but a subsequent Dense layer lacks built-in local connectivity and parameter sharing. (b) Optional: `(2×2×3+1)×32=416` trainable parameters; weights are reused spatially. (c) Kernel height, kernel width, **input channels**, **number of output filters**. (d) Each filter has a 2×2×3 kernel, sums contributions from all three input channels, adds **one** bias, and produces **one** map. Thirty-two filters give 32 maps; valid stride-1 output is `(27,27,32)` per image, **not 96** maps. (e) No: overfitting depends on data, other layers and training choices, and must be checked on validation data. (f) Yes; shared weights detect the same local pattern at a shifted feature-map location where the filter still fits. This is **equivariance**, not guaranteed invariance of the final prediction.


## Question 6.2 — Signed feature maps and ReLU (optional calculations)

The following 2×2 filters are applied to a 3×3 grayscale patch with stride 1, no padding, and Keras's cross-correlation convention (kernel is not flipped):

```text
Image X:       H filter (bias -1):       V filter (bias 0):
1  1  1        -1  -1                    -1   1
1  1  1         1   1                    -1   1
5  5  5
```

**Question:** (a) **Optional:** Compute H's preactivation 2×2 map and its ReLU output. (b) What does V detect and what is its map on X? (c) **Optional:** Flip X vertically, and calculate the H maps again. Why may ReLU show no response even if an edge exists? (d) Is a feature-map that is entirely zero for one image proof that a filter is useless? (e) How are a trained CNN's filters obtained? (f) Why is ReLU between convolutions useful?

**Model answer:** (a) Pre-ReLU `[[-1,-1],[7,7]]`; after ReLU `[[0,0],[7,7]]`. For example, on the bottom-left patch, weighted sum `−1−1+5+5=8`, plus bias `−1` gives `7`. (b) V measures left–right contrast; in this patch each row is constant, so the map is all zeros. (c) Flipped X has top row `5 5 5`, then two `1` rows; H gives `[[-9,-9],[-1,-1]]` before ReLU and all zeros afterward. ReLU removes *negative responses*, even when the reverse contrast is present. (d) No: a single input may not activate a useful filter; inspect many examples. (e) Filters begin from initial values and are updated through forward pass → loss → backpropagated gradients → optimizer steps; a learned kernel need not resemble a human-designed edge detector. (f) ReLU supplies nonlinearity. Without nonlinearities, stacks of affine convolutional operations still represent an affine transformation overall (subject to architecture/boundary details).


**Related coding practice:** Separate `Conv2D` and `ReLU` layers in a Fashion-MNIST network; verify a single output value from each convolution using the model's actual kernel weights and bias, including all 32 input channels in the second convolution. See [Inspecting CNN feature maps](../part_b_coding/section_06_feature_maps.md). Verification focuses on architecture, tensor shapes and manual-versus-model agreement rather than a brittle accuracy cutoff.
