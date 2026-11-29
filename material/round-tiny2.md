
# Jigsaw Round 1 — Share Your Tiny-2.1 Variant


## Goal

Explain **what you built, why you made those design choices, and what your experimental evidence shows**. Learn how three other students approached the same assignment.

You are **not** starting a new programming task. Bring your existing code, dataset, notebook, slides, logs, results, and trained model checkpoint.

## How this round works

1. Decide the presentation order (Presenters 1–4) at your table.
2. **Each presenter has 10 minutes total**, which includes their presentation and a short model demonstration. The other three table members listen and take notes.
3. **Audience questions follow immediately after each presentation.** Check whether the work satisfies the homework requirements, and ask about design choices, trade-offs, and unexpected results.
4. Repeat this process for Presenters 2, 3, and 4.
5. After all four presentations, compare your models and record your table's key findings.

**Discussion rule:** Ask for explanations and concrete evidence, not simple yes/no answers. An experiment that failed still provides valuable insight. If a requirement was not completed, state clearly what was attempted and what remains unresolved—do not invent results.

---

## 1. Presenter — Your 10-Minute Showcase

Use your **3–5 slides or one-page visual summary** from the homework. A short live demo is encouraged; saved outputs or logs are completely acceptable if running live is impractical.

| Topic | What to cover |
|---|---|
| **Dataset and task** | What is your Q&A topic? Why did you select it? How many total pairs did you create? Show two representative examples. |
| **Model configuration** | What architectural settings did you choose? Report `D`, `L`, `H`, and `HID`, and explain your design rationale. |
| **Implementation** | Show your completed local PyTorch code (PC) and your Keras implementation on Colab GPU. Provide evidence such as notebooks, terminal logs, or training plots. |
| **Controlled experiments** | Present the **three comparisons** required in the homework: identify what variable changed, what remained constant, and what the results showed. |
| **Model demonstration** | Present **4–6 test Q&A examples**: include at least one seen question, one unseen paraphrase, and one difficult or out-of-distribution question. |
| **Evaluation and reflection** | What worked best? What failed or produced unexpected behavior? What would you modify in a future iteration? |

**Parameter reference:** `D` = model vector width; `L` = number of Transformer blocks; `H` = number of attention heads; `HID` = intermediate hidden width of the feed-forward MLP.

---

## 2. Audience — Questions to Ask After Each Presentation

Select questions that probe design choices and verify that homework specifications were met. Across the discussion, ensure all four assignment areas are evaluated.

### A. Local baseline (Homework Part 1)

- Did you run the original Tiny-2.1 locally, including the CPU benchmark and training run? **Can you show the terminal log or benchmark results?**
- Did you evaluate the local checkpoint with sample questions? How did it respond?
- Did the weight export step complete successfully?

### B. Custom dataset (Homework Part 2)

- Did you prepare the required **80–150+ varied Q&A pairs**? Exactly how many pairs did you train on?
- Does your data conform to the formatting rules (printable ASCII plus newline; each sequence under 128 characters)?
- Did you hold out **5–10 unseen test questions** from the training data? How did you isolate them?
- How did you link `my_data.py` into your training pipeline? **How did you confirm the training script actually loaded your custom data?**
- How did the model perform across **seen prompts**, **unseen paraphrases**, and **unfamiliar prompts**? What do these results reveal about memorization versus generalization?

### C. Colab GPU and Keras implementation (Homework Part 3)

- Did you run your code on a Colab GPU runtime? Can you show the GPU device check output?
- How did you implement the Transformer architecture and training loop in Keras? Which layers or mechanisms were most challenging to replicate?
- Did you train the Keras model on your custom dataset? How did you verify data ingestion?
- How did your **PC / PyTorch** baseline compare to your **Colab / Keras** implementation in throughput and convergence? Were model configurations and batch sizes kept identical?

### D. Controlled experiments (Homework Part 4)

- Which **three design variables** did you test (e.g., `L`, `D`, `H`, `HID`, batch size, learning rate)?
- In each experimental run, **what single factor changed, and what was held constant?**
- What specific evidence supports your conclusions: training loss curves, parameter counts, step times, or sample generation quality?
- Did any experiment yield counterintuitive results? What is your hypothesis for why that occurred?

### E. Reflection and technical integrity

- If you used an AI assistant, **which suggestions did you independently verify, and what errors or hallucinations did you catch?**
- Which component of your submission is strongest? What parts remain incomplete or uncertain?
- What verification artifacts will you include in your final repository submission (code, notebooks, checkpoints, loss logs, README)?

> **Key follow-up question:** *"Can you show the code, terminal output, or plot that directly supports that conclusion?"*

---

## 3. Evidence Checklist

After each presentation, check the appropriate status: **Shown**, **Partial**, or **Not shown**. Use this table to structure your feedback. "Partial" indicates an attempt was made but not fully verified.

| Homework Requirement | Presenter 1 | Presenter 2 | Presenter 3 | Presenter 4 |
|---|:---:|:---:|:---:|:---:|
| Local CPU benchmark, training run, evaluation, and export | | | | |
| Custom dataset: size, format compliance, and examples | | | | |
| Held-out evaluation set and generalization test results | | | | |
| Verification that custom data was ingested during training | | | | |
| Colab GPU environment setup and verification | | | | |
| Comparative metrics: PyTorch (CPU) vs. Keras (GPU) | | | | |
| Three controlled experiments with isolated variables | | | | |
| Model demonstration, failure analysis, and reflection | | | | |

---

## 4. Cross-Model Comparison

Complete this comparison table as a group after all presentations are finished. Record concise, concrete details.

| Comparison Point | Presenter 1 | Presenter 2 | Presenter 3 | Presenter 4 |
|---|---|---|---|---|
| Dataset topic / total Q&A count | | | | |
| Architecture (`D`, `L`, `H`, `HID`) | | | | |
| Most informative experiment | | | | |
| Strongest observed capability | | | | |
| Primary failure mode or limitation | | | | |

### Table Findings

1. **One practical architecture or training insight learned from another presenter:**

   _Response:_

2. **One counterintuitive experimental result and the evidence behind it:**

   _Response:_

3. **One unresolved question your table has about Transformer behavior or optimization:**

   _Response:_

**Before moving to Round 2:** Confirm that every member has presented their work and that everyone can describe at least one key architectural difference among the four models.
