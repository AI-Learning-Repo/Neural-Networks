# Section 7 — CNN spatial operations

**Core ideas:** `VALID` and `SAME` padding; stride; border behavior; pooling windows; channels; effects of shape on the Dense head.

## Essential competencies

Use these competencies to guide your revision of CNN spatial operations.

| Essential concept or skill | Course location |
|---|---|
| Spatial reduction causes (`VALID` convolution border limits vs. stride-2 pooling dropping trailing rows/columns) | Theory 2 (Sec. 1); Activity 2 (Sec. 1) |
| Padding rules (`VALID` vs. `SAME`, zero padding, and asymmetric padding for even kernels vs. symmetric padding for odd kernels) | Theory 2 (Sec. 2); Activity 2 (Sec. 2) |
| Stride mechanics (filter step size, independence from parameter count, and effect on output size) | Theory 2 (Sec. 3); Activity 2 (Sec. 3) |
| Output shape formulas (`floor((n + P_total \- k) / s) + 1` for `VALID` and `ceil(n / s)` for `SAME`) | Theory 2 (Sec. 4); Activity 2 (Sec. 3 & 5) |
| Pooling behavior (max vs. average pooling, channel independence, and local shift tolerance vs. translation invariance) | Theory 2 (Sec. 5); Activity 2 (Sec. 4) |

## Question 7.1 — Two different reasons for shrinking

**Question:** A $28\times 28$ grayscale image passes through Conv2D(32, kernel_size=2, strides=1, padding="valid") to produce a $27\times 27$ feature map, and then through MaxPooling2D(pool_size=2, strides=2, padding="valid") to produce a $13\times 13$ map. Explain why the two operations reduce the spatial size for different reasons, explicitly stating what happens to row 26 and column 26 during pooling.

**Model answer:** VALID convolution shrinks 28 to 27 because the entire $2\times 2$ filter must fit inside the image borders, allowing only 27 valid starting positions (indices 0–26). Stride-2 VALID pooling shrinks 27 to 13 because it tiles non-overlapping $2\times 2$ windows at starting indices 0, 2, ..., 24 (covering indices 0–25), leaving the final row and column (index 26) outside any complete window so they are dropped.

**Curriculum reference:** Theory 2 (Sec. 1); Activity 2 (Sec. 1)

## Question 7.2 — Does max pooling guarantee shift invariance?

**Question:** A user claims that adding a $2\times 2$ MaxPooling2D layer with strides=2 makes a CNN invariant to horizontal translations. Using a one-dimensional analogy, the $1\times 4$ row $[0, 9, 0, 0]$ (where pooling windows cover indices $[0, 1]$ and $[2, 3]$), explain why this claim is false.

**Model answer:** For $[0, 9, 0, 0]$, max pooling outputs $[9, 0]$. Shifting 9 one pixel left to $[9, 0, 0, 0]$ keeps it inside the first window and still outputs $[9, 0]$ (local shift tolerance), whereas shifting 9 one pixel right to $[0, 0, 9, 0]$ crosses the window boundary and changes the output to $[0, 9]$. Because output stability depends on window alignment, max pooling provides limited local shift tolerance rather than true translation invariance.

**Curriculum reference:** Theory 2 (Sec. 5.4); Activity 2 (Sec. 4)

## Question 7.3 — Symmetric and asymmetric `SAME` padding

**Question:** When convolving a $28\times 28$ image at strides=1 with padding="same", explain why a $3\times 3$ kernel uses symmetric zero padding while a $2\times 2$ kernel requires asymmetric zero padding in TensorFlow/Keras, and state whether this changes the number of trainable parameters in either kernel.

**Model answer:** Preserving width/height 28 at stride 1 requires $P_{\mathrm{total}}=k-1$ padded positions per axis. A $3\times 3$ kernel has a center pixel and requires 2 extra positions per axis, splitting symmetrically (1 top/left, 1 bottom/right), whereas a $2\times 2$ kernel requires 1 extra position per axis, forcing an asymmetric split (0 top/left, 1 bottom/right). Padding adds zero-valued positions rather than weights, so trainable parameter counts remain unchanged ($3\times3\times C_{\mathrm{in}}+1$ and $2\times2\times C_{\mathrm{in}}+1$ per filter).

**Curriculum reference:** Theory 2 (Sec. 2.2–2.3, 4.3, 6.1); Activity 2 (Sec. 2)

## Question 7.4 — When do `VALID` and `SAME` produce identical values?

**Question:** A $28\times 28$ image passes through a $2\times 2$ Conv2D layer with strides=2. Calculate the output spatial dimensions under both padding="valid" and padding="same", and explain why both settings produce identical numerical outputs here when using the same input, kernel weights and bias even though they differ on a $5\times 5$ input.

**Model answer:** For $n=28$, $k=2$, $s=2$, VALID yields $\lfloor(28-2)/2\rfloor+1=14$ ($14\times 14$) and SAME yields $\lceil28/2\rceil=14$ ($14\times 14$). Because $P_{\mathrm{total}}=\max(0,(14-1)\times2+2-28)=0$, SAME adds no padding and evaluates the exact same positions as VALID. On a $5\times 5$ input, VALID gives $2\times 2$ while SAME gives $3\times 3$ by adding 1 zero-padded row/column for the border window.

**Curriculum reference:** Theory 2 (Sec. 2.4, 4.3); Activity 2 (Sec. 3)

## Question 7.5 — Flatten changes Dense parameter counts

**Question:** In a CNN, a $(6, 6, 32)$ feature tensor is passed through Flatten() into a Dense(256) layer. If upstream padding changes so the tensor entering Flatten() becomes $(7, 7, 32)$, calculate the new trainable parameter count of Dense(256) and explain why pretrained Dense(256) weights from the original model cannot be reused directly.

**Model answer:** The $(7, 7, 32)$ tensor flattens into $7\times 7\times 32 = 1{,}568$ values, giving Dense(256) $1{,}568\times 256 + 256 = 401{,}664$ trainable parameters (up from $1{,}152\times 256 + 256 = 295{,}168$). Because Flatten() assigns every spatial coordinate to dedicated dense weights, the original weight matrix has shape $(1152, 256)$ and is dimensionally incompatible with a 1,568-element input vector.

**Curriculum reference:** Theory 2 (Sec. 6.2); Activity 2 (Sec. 5)

**Related coding practice:** See [Padding, stride and pooling](section_07_padding_stride.md).
