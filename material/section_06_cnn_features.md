# Section 6 — CNN feature extraction

**Core ideas:** why convolution helps with images; local receptive fields and weight sharing; signed feature maps; ReLU before/after; learned versus hand-designed filters; one filter spans **all** input channels.

## Question 6.1 — Dense layer vs. convolutional layer on colour images

A team classifies 28 x 28 RGB images (input shape `28 x 28 x 3`). They compare two possible first layers:

- Option D: `Flatten` followed by `Dense(32)`. This layer has 75,296 trainable parameters.
- Option C: `Conv2D(32, kernel_size=(2, 2))`, stride 1, no padding (`"valid"`)

**(a)** A team member says: *"Flattening destroys the spatial information in the image, so a dense network cannot use it."* Is this statement accurate? Give a more precise statement of what a dense layer lacks compared with a convolutional layer.

**(b)** Calculate the number of trainable parameters in Option C. Show the formula you use, and explain in one sentence why it is so much smaller than Option D.

**(c)** Keras reports the kernel of Option C with shape `(2, 2, 3, 32)`. State what each of the four numbers means.

**(d)** Another team member writes this explanation of Option C:

> *"Each filter is applied separately to the red, green and blue channels, so each filter produces three feature maps, and each of those has its own bias. The layer therefore outputs 96 feature maps."*

Identify two errors in this explanation and correct them. What is the actual output shape of Option C for one image?

**(e)** The team concludes: *"Option C has far fewer parameters, so a CNN built from it cannot overfit."* Evaluate this conclusion in 1-2 sentences.

**(f)** In image A a short vertical edge is near the top-left corner; in image B the same edge is near the bottom-right. Will one Option C filter respond to the edge in both images? Explain in one sentence.

### Model answer

**(a)** Not accurate. Flattening only rearranges the `28 x 28 x 3 = 2,352` values into a vector; no pixel values are lost, and a dense layer can still learn which positions matter. What a dense layer lacks is a built-in structure: it has no local connectivity (each unit uses all inputs) and no weight sharing (it has separate weights for every position, so a pattern learned at one location is not automatically reused elsewhere). A convolutional layer builds both into the computation.

**(b)**
`(k_h * k_w * C_in + 1) * C_out = (2 * 2 * 3 + 1) * 32 = 13 x 32 = 416`

It is much smaller because each filter's 13 parameters are reused at every position in the image (weight sharing), while the dense layer needs a separate weight for every input value and every unit.

**(c)** `(kernel height = 2, kernel width = 2, input channels = 3 (R, G, B), number of filters / output channels = 32)`.

**(d)** Errors (any two, each corrected):
1. A filter is not applied separately per channel to give three maps. One standard filter spans all three channels (`2 x 2 x 3 = 12` weights); the three per-channel weighted sums are added together into one number per position -> one feature map per filter.
2. There is one bias per filter, added once after summing across channels - not one bias per channel.
3. Therefore the layer outputs 32 feature maps (number of output channels = number of filters), not 96.

Output shape: `28 - 2 + 1 = 27` -> `27 x 27 x 32`.

**(e)** Incorrect. Weight sharing makes the layer more parameter-efficient and is a useful bias for images, but fewer parameters do not guarantee that overfitting disappears - data size, training length, the rest of the network (e.g. a large dense head) and regularisation still matter; overfitting must be checked with validation loss.

**(f)** The conv filter uses the same weights at every position, so if it responds to the edge in image A and the same local patch occurs at a valid position in image B, it gives the same response, just at a shifted location in its feature map (translation equivariance). (edited) A dense neuron has separate weights for pixels at different spatial positions; unlike a convolutional filter, it does not automatically reuse the same learned weights to detect an edge at different locations. (edited) (Equivariance of the feature map does not mean the final prediction is guaranteed to be shift-invariant.)

**Curriculum Reference:** Theory 1 Part 1.1-1.4 (flatten, dense vs. conv parameter table), Part 3.3, Part 5.5 (equivariance vs. invariance), Part 8.1 (kernel bank shape); Demo 1 Section 21-24 (RGB filters, the same 416-parameter example); Activity 1 Q2, Q3, Q6, Q18, Q23.

## Question 6.2 — Reading feature maps before and after ReLU

Use the Keras convention (the kernel is not flipped), stride 1, no padding. A grayscale image patch and two fixed 2 x 2 filters are given:

```
Image X                 Filter H (bias b = -1)      Filter V (bias b = 0)
[ 1  1  1 ]             [ -1  -1 ]                  [ -1   1 ]
[ 1  1  1 ]             [  1   1 ]                  [ -1   1 ]
[ 5  5  5 ]
```

**(a)** Compute the 2 x 2 pre-activation feature map of filter H on X, then the map after ReLU. Show the calculation for at least one position.

**(b)** What is the output of filter V on X? Explain the result in terms of what V measures.

**(c)** The image is flipped upside down, so the bright row `5 5 5` is now the top row. Compute filter H's pre-activation map and post-ReLU map for the flipped image. The image still has a clear edge. Why is the post-ReLU map all zeros?

**(d)** In a trained CNN, Conv_1 is followed by a separate ReLU layer. For one particular test image, the post-ReLU map of Conv_1 filter 7 is entirely zero. A user proposes deleting filter 7 because "it is useless". Evaluate this proposal.

**(e)** Filters H and V above were designed by hand. In the trained CNN nobody chose the Conv_1 weights. Describe how those weights got their values, naming the stages involved, and state whether a learned filter must look like H or V.

**(f)** A user suggests: *"We can remove the ReLU layers between the convolutional layers; stacking more convolutions alone already makes the network deeper and more powerful."* Explain why this is wrong.

### Model answer

**(a)** Position (0,0), rows 0-1: `(-1)(1) + (-1)(1) + (1)(1) + (1)(1) = 0`, plus bias -1 -> -1. Position (0,1) is identical -> -1.
Position (1,0), rows 1-2: `(-1)(1) + (-1)(1) + (1)(5) + (1)(5) = 8`, plus bias -1 -> 7. Position (1,1) -> 7.

```
Pre-activation        After ReLU
[ -1  -1 ]            [ 0  0 ]
[  7   7 ]            [ 7  7 ]
```

H responds to top-to-bottom contrast (a horizontal edge where the bottom is brighter). The upper patches are uniform, so the weighted sum is 0 and the negative bias pushes it below zero; ReLU sets these to 0.

**(b)** All zeros: `[[0, 0], [0, 0]]`. V compares the right column with the left column (left-to-right contrast). Every row of X is constant, so there is no left-right contrast and the positive and negative weights cancel exactly.

**(c)** Pre-activation `[[-9, -9], [-1, -1]]` (top patches: -5-5+1+1 = -8, -1 -> -9; bottom patches: 0 - 1 = -1); after ReLU all zeros.
The edge is still there, but now the top is brighter than the bottom, so H gives negative responses (the sign shows the direction of the contrast). ReLU turns every negative value into 0, so the map is all zeros even though the image has an edge.

**(d)** Not justified. The zero map describes filter 7's response to one image only: none of its pre-activations (sum + bias) were positive for this input - as in part (c), that can even happen when a strong pattern of the opposite contrast is present. The same filter may respond strongly to other images, and later layers may rely on it. To judge usefulness one would have to look at its responses over many images, not a single map.

**(e)** The weights start from initial (random) values. During training: forward pass -> predictions; loss (e.g. sparse categorical cross-entropy) compares predictions with labels; backpropagation computes the gradient of the loss with respect to every filter weight (a shared weight collects gradient contributions from all positions where it was used); the optimizer (e.g. Adam) updates the weights; repeat over mini-batches and epochs. The filters are learned to reduce the classification loss, so they are not required to look like H or V or any human-interpretable edge detector.

**(f)** Without an activation, a convolution is just a weighted sum plus bias (a linear/affine operation). Stacking several convolutions without intervening nonlinear operations still gives an affine transformation overall, so those layers alone do not enable nonlinear input-output relationships. Removing ReLU does not necessarily make the entire CNN affine if other nonlinear operations, such as max pooling, remain. (edited) This does not mean a single convolution with the same kernel size can represent every stacked convolution. (edited) ReLU adds nonlinearity between the layers, which is what lets deeper layers build more complex combinations of features.

**Curriculum Reference:** Theory 1 Part 4 (sliding 3 x 3 -> 2 x 2 example), Part 4.7 (cross-correlation convention), Part 5.1-5.2 (horizontal/vertical contrast, signed responses), Part 6.1-6.3 (fixed vs. learned filters, learning cycle), Part 7.1-7.4 (ReLU, all-zero filter 2 example, why nonlinearity is needed); Activity 1 Q5, Q7, Q9, Q10, Q14, Q20; Demo 2 (manual vs. learned filter).

**Related coding practice:** Separate `Conv2D` and `ReLU` layers in a Fashion-MNIST network; verify a single output value from each convolution using the model's actual kernel weights and bias, including all 32 input channels in the second convolution. See [Inspecting CNN feature maps](section_06_feature_maps.md). Verification focuses on architecture, tensor shapes and manual-versus-model agreement rather than a brittle accuracy cutoff.
