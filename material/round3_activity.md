# Round 3 — Shared Group Activity: One Question, One Transformer

**Complete together at your Round 3 table (Themes A, B, C, and D).**  
This is a collaborative analysis and tracing activity.

**Standard reference prompt:**

```text
Question:        What is the capital of Finland?
Prompt sequence: what is the capital of finland?\n
Target answer:   Helsinki
```

*Note:* This target answer illustrates the theoretical autoregressive mechanism; trained checkpoints may produce different outputs. Assume the standard Tiny-2.1 baseline specifications throughout: `VOCAB=97`, `D=96`, `L=4`, `H=4`, `HID=256`.

---

## Activity 1 — Rebuild the Complete Pipeline

Open or print the **[blank pipeline diagram (SVG)](./img/round3_blank_pipeline.svg)**.

**Word Bank (place each concept in its correct numbered position):**

- Token IDs
- Token + position embeddings
- Four Transformer blocks ($L=4$)
- Final RMSNorm
- 97 character logits
- Last-position selection (`argmax`)
- Append character or halt on newline

Start with the input prompt and assign the seven terms to boxes 1 through 7. Ensure your loop indicates the correct feedback flow: once a character is selected and appended, the **entire extended string** restarts at the embedding stage—it is never fed directly into an intermediate Transformer block.

**Discussion prompt:** Why can the network process the entire prompt sequence in a single forward pass during training, yet must generate characters one at a time during inference?

_Table explanation:_

____________________________________________________________________________

____________________________________________________________________________

---

## Activity 2 — Operations Inside a Single Transformer Block

Use the following architectural terms:  
**RMSNorm (`n1`) · Multi-head causal attention · First residual addition · RMSNorm (`n2`) · MLP (`f1 → ReLU → f2`) · Second residual addition**

List the operations in exact execution order:

| Step | Sublayer Operation | Architectural Purpose (one concise phrase) |
|:---:|---|---|
| **1** | | |
| **2** | | |
| **3** | | |
| **4** | | |
| **5** | | |
| **6** | | |

**Structural Challenge:** Identify both residual shortcut paths. Why does the **second** residual connection add its update to the post-attention vector (`x_mid`) rather than resetting back to the block's initial input (`x`)?

_Table explanation:_

____________________________________________________________________________

---

## Activity 3 — Technical Verification Checks

Solve these check problems as a table without a calculator. Provide a brief mathematical or structural reason for each answer.

| Question | Answer & Technical Reason |
|---|---|
| **A.** What integer ID represents the prompt's trailing newline character (`\n`)? | |
| **B.** The ASCII code for lowercase `f` is 102. What is its Tiny-2.1 token ID? (`ID = ASCII − 30`) | |
| **C.** The character `n` appears twice in `finland`. Why are its combined embedding vectors non-identical? | |
| **D.** Four attention heads divide 96 feature dimensions equally. What is the feature width ($D_{head}$) per head? | |
| **E.** The MLP projects vectors from width 96 to `HID=256`. What dimension must $f_2$ project back to, and why? | |
| **F.** Apply the ReLU activation function to the vector: `[2.0, -3.0, 0.5, -1.0]`. | |
| **G.** If a sublayer produces an update vector of all zeros, and the residual skip input value is `5.0`, what is the resulting output value? | |
| **H.** Under causal masking, can a token at sequence index 2 attend to sequence index 3? Why or why not? | |
| **I.** Does passing a vector through RMSNorm change the factual information stored in the network weights? | |

---

## Activity 4 — Trace Single-Character Generation

Assume the network receives the prefix:

`what is the capital of finland?\n`

At the final prompt position, the output projection produces the following illustrative top logit values:

| Candidate Character | Logit Score |
|:---:|:---:|
| `H` | 2.1 |
| `P` | 1.3 |
| `\n` | 0.4 |

1. Which character is selected under **greedy decoding** (`argmax`)? __________
2. What is the exact extended sequence passed into the next forward pass? ____________________________
3. What computational steps must the model execute to predict the subsequent character? ____________________
4. The input prompt already contains a newline at the end. Why does this existing newline not terminate generation immediately? __________________________________________
5. What occurs when the model eventually emits a newly generated newline (`\n`) as its top prediction? __________

**Architectural prompt:** Why does the generation loop extract logits exclusively from the sequence's **final token position** instead of taking predictions from every position simultaneously?

_Table explanation:_

____________________________________________________________________________

---

## Activity 5 — Input Variation: Finland vs. France

Consider the modified prompt:

`what is the capital of france?\n`

Analyze the downstream impact:

1. Which specific input tokens and positional indices differ compared to the original prompt? __________________________________________
2. Do the trained parameters (weights and biases) of the model change when the prompt changes? ______
3. Does the computation still execute the exact same sequence of embeddings, attention, RMSNorm, residuals, MLP, and logit projections? ______
4. What is the factually accurate next character? __________
5. Is the model guaranteed to predict this correct character? Why or why not? __________________________________________

---

## Final Group Synthesis

Have each expert contribute **one clear sentence** to produce a unified technical description of the complete generation pipeline.

**Table Synthesis:**

____________________________________________________________________________

____________________________________________________________________________

____________________________________________________________________________

**One unresolved question your table wants to investigate further:**

____________________________________________________________________________

**Before submitting:** Confirm that every member at your table can explain the full pipeline end-to-end, not just their individual expert theme.
