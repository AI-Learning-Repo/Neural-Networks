# Jigsaw Round 3 — Teach the Transformer and Connect the Pieces


## Your Mission

Teach the topic your Round 2 table mastered, learn the other three components from your new teammates, and **collaboratively trace how a Transformer processes a language prompt from input to output**.

Continue using the standard reference example:

> **Question:** What is the capital of Finland?  
> **Input prompt:** `what is the capital of finland?\n`  
> **Factual target:** **Helsinki** *(illustrative trace example; specific checkpoints may vary)*

No code execution or model training is required in this round. Use your Round 2 teaching notes, diagrams, and the interactive visualizations as needed.

## 1. Move to Your New Table

Each Round 3 table consists of one **Theme A** expert, one **Theme B** expert, one **Theme C** expert, and one **Theme D** expert.

![Round 3 seating map](./img/round3_seating_map.svg)

If you need assistance locating your table, consult the seating map or check with the teaching staff using your original Round 2 table number and assigned seat number (1–4).

## 2. Teach the Pipeline in Sequence (A → B → C → D)

Present your topics **in chronological order** so your table traces the true forward-pass flow of information through the architecture.

| Expert | Focus to Explain and Demonstrate | Diagnostic Check Question to Ask |
|---|---|---|
| **A — Text to Vectors** | Character IDs, autoregressive training targets, token and positional embeddings | *Why does the model require both a token embedding and a positional embedding?* |
| **B — Multi-Head Attention** | Context aggregation, Query/Key/Value roles, causal attention mask, four parallel heads | *Why is causal masking mandatory during training? What goes wrong if future tokens are visible?* |
| **C — Inside the Block** | RMSNorm pre-normalization, first residual skip, position-wise MLP, second residual skip | *Why does the MLP expand from 96 to 256 dimensions and then project back down to 96?* |
| **D — Decoding and Output** | Stacking four blocks sequentially, final RMSNorm, logit projection/weight tying, autoregressive generation loop | *Why does the model output 97 logits when hidden vectors have width 96, and why is inference repeated one character at a time?* |

### Table Teaching Guidelines

- **Lead the explanation:** Present your core concepts clearly, walk through your prepared example or diagram, and ask your two diagnostic questions.
- **Engage actively as a learner:** When listening, take notes, ask clarifying questions, and restate the mechanism in your own words to confirm your understanding.
- **Verify before moving forward:** Do not advance to the next theme until every person at the table can answer the current theme's check questions.
- Keep explanations concrete and jargon-free before introducing mathematical shapes.

## 3. Complete the Shared Group Activity

Open the **[Round 3 Activity Handout](round3_activity.md)**. Your table will submit **one completed copy** representing your combined work.

The activity tasks your table with:

1. **Reconstructing the full pipeline:** Label the numbered boxes in the [pipeline diagram](./img/round3_blank_pipeline.svg).
2. **Detailing a Transformer block:** Map the sublayer operations in exact sequence, including both residual connections.
3. **Completing quantitative and structural checks:** Verify character IDs, tensor dimensions, attention constraints, and ReLU transformations.
4. **Tracing single-character generation:** Step through greedy decoding and distinguish between the prompt's trailing newline and the model's generated stop character.
5. **Evaluating input perturbations:** Analyze what changes internally when the prompt is switched from Finland to France.

If working on paper, fill in the printed diagram directly. If working digitally, enter your labels and answers directly into the Markdown file.

## 4. Final Table Teach-Back

Without referring to your notes, synthesize your understanding by completing this summary as a table:

> When Tiny-2.1 receives the prompt about the capital of Finland, the text is first converted into __________. Next, the model adds __________. Multi-head attention then __________. The four Transformer blocks sequentially __________. At the final step, the model computes __________ to select __________ and repeats the cycle until __________.

Ensure that every team member contributes at least one core component of the explanation.

### Table Verification Checklist

- [ ] Every member can explain character token IDs, training loss masking, and positional embeddings.
- [ ] Every member can explain self-attention routing, Q/K/V roles, causal masking, and parallel heads.
- [ ] Every member can trace RMSNorm, residual skip connections, and the position-wise MLP.
- [ ] Every member can trace four sequential blocks leading to the 97 vocabulary logit scores.
- [ ] Every member can explain why generation proceeds one character at a time and how the stop condition triggers.

**Deliverables:** One completed group activity sheet, one fully labeled pipeline diagram, and one question your table wants to explore further.
