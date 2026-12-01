# Section 7 — CNN spatial operations


**Core ideas:** `VALID` and `SAME` padding; stride; border behavior; pooling windows; channels; effects of shape on the Dense head. The questions below retain all five original ideas.

## Question 7.1 — Two different reasons for shrinking 

**Question:** A 28×28 grayscale image becomes 27×27 after `Conv2D(kernel_size=2, strides=1, padding="valid")`. `MaxPooling2D(pool_size=2, strides=2, padding="valid")` then becomes 13×13. Why do the two reductions happen? What happens to row and column index 26 of the **27×27 feature map**?

**Model answer:** The 2×2 valid convolution needs a fully contained window; there are 27 start positions on each axis. Valid 2×2 stride-2 pooling on length 27 uses start indices 0,2,…,24, covering indices 0–25. The last row and column (index 26) are left out because no full 2×2 pooling window fits there. The shrinking mechanisms are different: no-padding filter coverage versus nonoverlapping pooling windows that omit an incomplete trailing window.

## Question 7.2 — Does max pooling guarantee shift invariance?

**Question:** Use this **one-dimensional analogy**, with pooling windows `[0,1]` and `[2,3]`: `A=[0,9,0,0]`. Compare its pairwise max outputs with shifting the `9` left to `B=[9,0,0,0]` and right to `C=[0,0,9,0]`. Why does a comparable 2D max pool offer only *limited* shift tolerance?

**Model answer:** A pools to `[9,0]`, B to `[9,0]` and C to `[0,9]`. Moving a maximum **within** a pooling window can preserve the pooled output, but crossing a pooling boundary changes which output position receives the maximum. Two-dimensional pooling behaves analogously along both axes. Therefore pooling does not guarantee global translation invariance.

## Question 7.3 — Symmetric and asymmetric `SAME` padding 

**Question:** For stride-1 `SAME` convolution on a 28×28 image, explain the difference between padding for 3×3 and 2×2 kernels in TensorFlow/Keras. Does padding add trainable weights?

**Model answer:** At stride 1, maintaining size requires total padding `kernel_size−1` along each axis: 3×3 needs two positions, split one on each side; 2×2 needs one, necessarily asymmetric. TensorFlow normally puts an extra position on the bottom/right (0 top/left, 1 bottom/right). Padding adds input values (typically zeros), not kernel parameters, so trainable parameter counts are unchanged.

## Question 7.4 — When do `VALID` and `SAME` produce identical values? 

**Question:** Apply a 2×2 convolution, stride 2, to 28×28 and then 5×5 inputs. Compare `VALID` and `SAME` output sizes. Under what condition are their convolution results identical?

**Model answer:** For 28×28, both are 14×14, and `SAME` requires **no padding**, so if the same kernel and bias are used their evaluated windows and numeric outputs coincide. For 5×5, `VALID` gives 2×2, while `SAME` gives 3×3 with a padded border window. The matching size alone does not generally imply matching values; here the key fact is **zero additional padding with identical evaluation positions**.

## Question 7.5 — Flatten changes Dense parameter counts 

**Question:** An existing CNN produces `(6,6,32)` just before Flatten and a Dense(256) head. A padding change produces `(7,7,32)`. Why can the previous Dense weights no longer be loaded into that Dense layer unchanged? Optionally calculate both parameter counts.

**Model answer:** Flatten lengths are 6×6×32=1152 versus 7×7×32=1568, so Dense weight matrices have shapes `(1152,256)` and `(1568,256)` respectively; the earlier matrix cannot be assigned directly to the new layer. **Optional:** counts including 256 biases are 295,168 and 401,664. The convolutional kernel's own parameter count does not depend on the input's spatial height/width. This is a question about **existing weights' shape compatibility**, not about pretrained-model transfer learning.

**Related coding practice:** Run convolution and pooling under four padding/stride settings and check equivalent outputs when no padding is added. **Important correction to the original coding proposal:** Changing only the *first* 2×2 convolution from `VALID` to `SAME` does **not** change the final Flatten length in this exact two-pooling architecture: the first pool gives 14 rather than 13, but after a valid second convolution and valid second pool, *both* end at `6×6×32`. To obtain `7×7×32`, a second change is necessary—for instance, use `SAME` in **both convolution layers** (with the given valid pooling layers). The worked Markdown guide compares all three architectures and shows their true parameter counts. See [Padding, stride and pooling](../part_b_coding/section_07_padding_stride.md).
