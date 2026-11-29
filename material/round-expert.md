# Jigsaw Round 2 — Become an Expert


## Your Mission

Work with your table to master **one specific stage of how Tiny-2.1 processes language**. In Round 3, you will move to a newly formed table and teach this topic to three peers who studied the other components.

**Every member at your table must be able to teach the entire assigned theme.** Do not split your theme into sub-tasks where individuals only understand one fragment.

Throughout the workshop, use this standard reference example:

> **Question:** What is the capital of Finland?  
> **Input prompt:** `what is the capital of finland?\n`  
> **Factual target:** **Helsinki**

*Note:* This prompt is an illustrative trace example. A specific trained model checkpoint may produce different output. When analyzing dimensions and tensor shapes, use the **standard Tiny-2.1 baseline** (`D=96`, `L=4`, `H=4`, `HID=256`, `VOCAB=97`), even if your individual homework model used different hyperparameters.

## Expert Themes

| Tables | Theme | Core Concepts to Teach |
|---|---|---|
| **1 and 2** | **A — Text, Training, and Embeddings** | Character tokenization; next-token prediction targets; token and positional embedding vectors |
| **3 and 4** | **B — Multi-Head Causal Attention** | Contextual routing; Query, Key, Value interactions; causal masking; parallel attention heads |
| **5 and 6** | **C — Inside the Transformer Block** | RMSNorm pre-normalization; residual connections; position-wise MLP (`Linear → ReLU → Linear`) |
| **7 and 8** | **D — Output Generation and Decoding** | Stacking $L=4$ blocks; character logit projection; weight tying; autoregressive generation loop |

![The four expert themes](./img/round2_four_themes.svg)

## Table Preparation Checklist

- [ ] **Master the concepts:** Every member can clearly explain all three core concepts in plain technical language without reading verbatim from notes.
- [ ] **Prepare a demonstration:** Have one concrete calculation, diagram, or visualization ready to walk through.
- [ ] **Formulate check questions:** Prepare **two diagnostic questions** that test conceptual understanding rather than rote recall.
- [ ] **Establish continuity:** Explain clearly where your stage receives its inputs and what it passes to the next stage.
- [ ] **Rehearse:** Have each table member deliver a brief practice explanation and field a question from a teammate.
- [ ] **Teaching summary:** Ensure each member has their own completed teaching notes to carry to Round 3.

**Pedagogical guideline:** Explain the high-level intuition first, then introduce tensor shapes and arithmetic to make the concept concrete. You do not need to write code or train models in this round.

---

## Theme A — Text, Training, and Embeddings

**Tables 1 and 2**

### Core Concepts to Teach

1. **Character Tokenization:** Tiny-2.1 operates directly on raw characters rather than subwords or words. Each character maps to a unique integer ID. For standard printable ASCII characters, the formula is `ID = ord(character) - 30`. The newline character is assigned a reserved index: `ID = 1`.
2. **Next-Token Autoregressive Objective:** During training, the network is trained to predict the character immediately following the observed prefix. In supervised Q&A pairs, a loss mask zeroes out prompt losses so gradient updates focus exclusively on generating the answer characters.
3. **Token and Positional Embeddings:** Discrete integer IDs cannot be processed directly by neural network layers. An embedding lookup table maps each ID to a continuous learned vector of width `D=96`. Because standard self-attention contains no inherent sequence awareness, a learned positional embedding of width `96` is added element-wise to indicate the token's position in the sequence.

### Worked Example

```text
Input character:     'f'         '?'       \n (newline)
Numerical ID:        72          33           1

Training transition:
Observed prefix:     ...finland?\n
Target character:    'H' (first character of the answer)
```

*Important technical distinction:* The newline terminating the generated answer is an end-of-sequence token produced by the model—it is distinct from the newline supplied at the end of the input prompt.

### Demonstration & Visual Aid

Demonstrate how the two occurrences of the letter `n` in `finland` are processed: both share the exact same character ID (`80`) and identical token embedding vectors, but they receive different positional embedding vectors, producing distinct combined input vectors.

**Diagnostic check questions to prepare for your peers:**

- Why can't a neural network simply process the scalar integer ID `72` directly instead of looking up a 96-dimensional vector?
- Why do the two identical characters `n` in `finland` have different vector representations before entering the first Transformer block?

**Connection to Theme B:** These position-aware vectors form the input matrix passed directly into the first multi-head attention layer.

**Interactive demos:** [Visualization 1](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_1_generation_and_training.html) · [Visualization 2](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_2_token_and_position_embeddings.html)

---

## Theme B — Multi-Head Causal Attention

**Tables 3 and 4**

### Core Concepts to Teach

1. **Self-Attention Mechanism:** Attention allows each sequence position to dynamically gather information from other positions. Attention weights represent normalized similarity scores that dictate how much information from earlier positions is pooled into the current position's representation.
2. **Queries, Keys, Values, and Causal Masking:**
   - **Query ($Q$):** What the current token position is looking for.
   - **Key ($K$):** What features each preceding token advertises.
   - **Value ($V$):** The actual content or information payload passed forward.  
   A lower-triangular causal attention mask sets attention weights to $-\infty$ (0 after softmax) for all future positions, strictly preventing information leakage from subsequent tokens.
3. **Multi-Head Parallelism:** In Tiny-2.1, $H=4$ attention heads compute representations concurrently. The 96-dimensional representation is split across 4 subspaces of dimension $D_{head} = 24$. Each head attends to different contextual relationships before their outputs are concatenated and projected back to width 96.

### Worked Example

For an abbreviated sequence `f i n ?` at positions `0, 1, 2, 3`, the causal visibility matrix is:

```text
               f   i   n   ?
Position 0 (f) [1,  0,  0,  0]
Position 1 (i) [1,  1,  0,  0]
Position 2 (n) [1,  1,  1,  0]
Position 3 (?) [1,  1,  1,  1]

1 = Position is visible (allowed to attend)
0 = Future position is masked out (blocked)
```

In the full reference question, the final character of the prompt can attend to all preceding prompt characters.

### Demonstration & Visual Aid

Draw the causal mask matrix above or display an attention heatmap. Clarify that **having four parallel heads inside one block is completely different from stacking four sequential Transformer blocks**.

**Diagnostic check questions to prepare for your peers:**

- What catastrophic failure occurs during training if causal masking is omitted from an autoregressive language model?
- What functional difference exists between splitting a layer into four attention heads versus stacking four sequential Transformer blocks?

**Connection to Theme C:** The multi-head attention output represents an additive update vector that is passed to the first residual addition of the Transformer block.

**Interactive demos:** [Visualization 3](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_3_similarity_attention.html) · [Visualization 4](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_4_qkv_causal_attention.html) · [Visualization 5](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_5_multihead_attention.html)

---

## Theme C — Inside the Transformer Block

**Tables 5 and 6**

### Core Concepts to Teach

1. **RMSNorm (Root Mean Square Normalization):** Tiny-2.1 uses a Pre-LN design. RMSNorm rescales incoming feature vectors by their root-mean-square magnitude prior to entering the multi-head attention sublayer and prior to entering the MLP. This prevents activation explosions and stabilizes gradient flow during backpropagation.
2. **Residual Connections:** Each sublayer computes an additive modification ($\Delta x$) rather than directly replacing the input: $\text{output} = x + \text{Sublayer}(\text{RMSNorm}(x))$. These skip connections provide an uninterrupted gradient highway, allowing deep networks to train effectively without vanishing gradients.
3. **Feed-Forward MLP (Multi-Layer Perceptron):** While attention routes information *across different positions*, the MLP processes each position *independently and identically*. The MLP expands feature width via $f_1$ ($96 \to 256$), applies a non-linear ReLU activation, and projects back down via $f_2$ ($256 \to 96$).

### Worked Example

```text
Residual skip:   Input vector x + Sublayer update Δx = Output vector
                 Example scalar slice: 5.0 + 0.0 = 5.0

ReLU activation: [-2.4, 3.1, -0.5, 0.0] → [0.0, 3.1, 0.0, 0.0]

MLP projections: Input (96) ──f1──> Hidden (256) ──ReLU──> Hidden (256) ──f2──> Output (96)
```

*Shape note:* `HID = 256` refers exclusively to the internal expansion dimension of the MLP. It is not the attention head dimension or the vocabulary size.

### Demonstration & Visual Aid

Walk through the block diagram below. Clearly point out the **two distinct residual skip paths**: one bypassing multi-head attention, and the second bypassing the MLP.

![One complete pre-norm block](./img/round2_one_transformer_block.svg)

**Diagnostic check questions to prepare for your peers:**

- If the multi-head attention layer produces an update vector of all zeros, what is the output after the first residual addition?
- Why must the second projection matrix ($f_2$) in the MLP map activations from 256 back to 96 before the second residual addition can occur?

**Connection to Theme D:** Tiny-2.1 stacks this exact block architecture four times in sequence, feeding the output of Block $k$ directly into Block $k+1$.

**Interactive demos:** [Visualization 6](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_6_rmsnorm.html) · [Visualization 7](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_7_residual_connections.html) · [Visualization 8a](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_8a_feed_forward_mlp.html)

---

## Theme D — Output Generation and Decoding

**Tables 7 and 8**

### Core Concepts to Teach

1. **Block Stacking ($L=4$):** Tiny-2.1 chains four identical Transformer blocks sequentially. Each block receives a sequence of 96-dimensional vectors and outputs an updated sequence of 96-dimensional vectors. Deeper blocks extract increasingly abstract semantic relationships.
2. **Logit Projection and Weight Tying:** The final representation from Block 4 passes through a concluding RMSNorm layer. To convert this 96-dimensional vector into token probabilities, the model computes dot products against a projection matrix containing 97 character vectors (one per vocabulary item), yielding **97 unnormalized logit scores**. Under **weight tying**, this output projection matrix shares the exact same weight parameters as the initial token embedding matrix.
3. **Autoregressive Generation Loop:** At inference time, the model evaluates the 97 logits at the **very last position** of the sequence. In greedy decoding, it selects the character with the maximum logit (`argmax`), appends this single character to the input sequence, and re-executes the forward pass. This process repeats until the model generates a newline character (`ID = 1`) or reaches the maximum sequence length limit.

### Worked Example

```text
Given input prompt:    what is the capital of finland?\n
Autoregressive steps:  Step 1 predicts 'H' → append 'H'
                       Step 2 predicts 'e' → append 'e'
                       Step 3 predicts 'l' → append 'l'
                       ...
                       Step 9 predicts '\n' → STOP token detected; generation halts.
```

### Demonstration & Visual Aid

Sketch four sequential blocks in series, followed by the final RMSNorm and the $96 \to 97$ logit projection. Emphasize that the hidden vector size remains 96 throughout all layers, expanding to 97 only at the final vocabulary projection.

**Diagnostic check questions to prepare for your peers:**

- Why does the model produce 97 logit scores at the output when all internal representations have dimension 96?
- Why must the model append each generated character and execute a full forward pass again, rather than outputting the entire multi-character word in a single pass?

**Connection back to Theme A:** Every newly generated character is appended to the sequence and converted into an integer ID and position-aware embedding vector for the subsequent forward pass.

**Interactive demos:** [Visualization 8b](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_8b_complete_transformer_block.html) · [Visualization 9a](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_9a_weight_tying.html) · [Visualization 9b](https://ai-learning-repo.github.io/resources/demo/nlp/visualization_9b_autoregressive_generation.html)

---

## Before Leaving Round 2

Conduct a quick table rehearsal before moving to your Round 3 groups. Each member should take a turn explaining the entire theme and answering one check question without reading from notes.

Write your two best check questions and your worked example on your personal reference sheet to take with you to Round 3.
