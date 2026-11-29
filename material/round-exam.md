# Round 4 — Exam Question Bank Workshop


## Purpose

In Rounds 1–3, you analyzed Tiny-2.1 and mapped out how Transformers process text. In this final round, your table will shift focus to the first three major course modules and contribute directly to the official question bank for the upcoming exam.

Your goal is to identify core competencies and write clear, rigorous questions with complete model answers and marking rubrics.

---

## Upcoming Exam Structure & Ground Rules

The exam evaluates conceptual understanding and practical implementation across two distinct parts:

| Section | Format | Duration | Scope and Skills Evaluated |
|---|---|:---:|---|
| **Part 1** | Closed-book; written concepts; **no AI assistance permitted** | **80 min** | Explain architectural trade-offs, interpret diagnostic outputs, compare mechanisms, and spot errors. |
| **Break** | Transition between sections | **20 min** | — |
| **Part 2** | Hands-on coding in Google Colab; **Gemini is permitted** | **80 min** | Implement, debug, modify, verify, and explain model code. |

### The Question Bank Agreement

* **Exam Selection:** At least **50% of the total marks** on each exam version (morning and afternoon) will be drawn or adapted directly from the high-quality questions contributed during this workshop. Final questions may vary in parameter values, dataset choice, or wording, but the core tasks will remain equivalent.
* **Shared Practice Resource:** After the workshop, the teaching staff will consolidate, edit, and publish the verified question submissions into a shared study bank accessible to the entire class.

### Strict Scope Boundaries

* **Topics Assessed:** 
  1. How neural networks learn (regression and classification).
  2. Deep neural networks (DNNs / MLPs).
  3. Convolutional neural networks (CNNs).
* **Excluded Topics:** Transformers will **not** appear on the exam (evaluated via homework and Rounds 1–3). Pretrained foundation models, transfer learning, and optional extensions are also excluded.
* **Calculations:** Mathematical arithmetic is capped at **5–10% of total exam marks**. Prioritize conceptual reasoning and structural understanding over lengthy manual derivations.
* **Part Separation:** A question must belong strictly to **Part 1 (Closed-Book)** or **Part 2 (Colab)**—never both. Part 1 questions may ask students to interpret a small provided code snippet or diagram, but must not require writing executable code.
* **Plotting:** Students will **not** be asked to write Matplotlib or Seaborn plotting code from scratch. Questions may provide generated curves and ask students to diagnose training dynamics.

---

## 1. Table Focus Areas

Remain in your mixed tables from Round 3. Each table is assigned a dedicated focus area to ensure complete, balanced coverage of the curriculum:

| Table | Assigned Topic | Core Concepts to Address | Primary Source Material |
|:---:|---|---|---|
| **1** | **A1 — Regression: Predictions & Loss** | Weighted sums, weights vs. biases, linear output layers, forward passes, residual error, mean squared error (MSE), interpretation of gradients | *How Neural Networks Learn* Theory; Regression Demo 1 & Activity 1 |
| **2** | **A2 — Binary Classification** | Logits, odds vs. probabilities, sigmoid activation, binary cross-entropy (BCE) loss, target label encodings, classification vs. regression outputs | *How Neural Networks Learn* Theory; Classification Demo 2 & Activity 2 |
| **3** | **A3 — Optimization & Parameter Updates** | Backpropagation vs. optimizer update step, partial derivatives, learning rate dynamics, batch vs. mini-batch vs. SGD, epoch vs. step count | *How Neural Networks Learn* Theory & Activities; *From Small NNs to Large-Scale Training* |
| **4** | **B1 — DNNs: Data & Architecture** | MNIST vs. CIFAR-10 characteristics, grayscale vs. RGB channel shapes, tensor dimensions, `Flatten`, hidden `Dense` layers, ReLU activations, shallow vs. deep trade-offs | *Image Classification with DNNs* Theory; MNIST & CIFAR-10 Activities |
| **5** | **B2 — DNNs: Training & Evaluation** | Softmax multi-class output, one-hot vs. integer labels, categorical cross-entropy loss matching, train/val/test splits, overfitting, early stopping | *Image Classification with DNNs* Theory; MNIST & CIFAR-10 Activities |
| **6** | **C1 — CNNs: Feature Extraction** | Motivation for convolution, local receptive fields, parameter sharing, kernels/filters, activation feature maps, intermediate ReLU, multi-channel input handling | CNN Theory 1, Demo 1 & Activity 1 |
| **7** | **C2 — CNNs: Spatial Operations** | `VALID` vs. `SAME` padding, stride mechanics, max pooling vs. average pooling, output shape calculation formulas, retention vs. loss of spatial detail | CNN Theory 2 (Core Sections 1–6); CNN Activity 2 (Core Sections 1–5) |
| **8** | **C3 — CNNs: Complete Pipeline** | End-to-end architectures: Conv → Pool → Flatten → Dense → Softmax, reading network diagrams, interpreting `model.summary()`, training verification | CNN Theory 1, Demo 1 & Activity 1; CNN Theory 2 (Core Sections) |

---

## 2. Table Deliverables

Your table will author and submit **one complete contribution package** containing the three tasks below.

### Task A — Map 5–6 Essential Competencies

Identify the five or six most critical concepts or skills within your assigned topic. Record where they appear in the course materials and justify why each is essential.

| Essential Concept or Skill | Course Location (Theory / Activity section) | Why It Is Essential to Test |
|---|---|---|
| 1. | | |
| 2. | | |
| 3. | | |
| 4. | | |
| 5. | | |
| 6. *(optional)* | | |

*Validation question:* If an exam omitted this concept entirely, would it fail to verify whether a student is competent in this module?

---

### Task B — Author Two Closed-Book Concept Questions (Part 1)

Draft **two distinct concept questions** suitable for an 80-minute, no-AI written exam.

For **each** question, provide:
1. **The Question Prompt:** Clear, unambiguous wording as it would appear on the exam paper.
2. **Model Answer:** A complete, exemplar response demonstrating the required technical reasoning.
3. **Marking Rubric:** Total marks and specific criteria detailing how partial and full credit are awarded.
4. **Curriculum Reference:** The specific theory section, activity, or notebook this question targets.

*Design recommendations:* Prioritize questions that ask students to **explain mechanisms, compare two scenarios, diagnose a failure mode, or interpret a small diagram or output table**. Avoid obscure trivia, trick questions, or memorization of raw syntax.

---

### Task C — Author One Colab Coding Challenge (Part 2)

Design **one hands-on programming challenge** suitable for an 80-minute Colab session where Gemini is available. Because students have access to AI assistance, the challenge must assess whether they can **execute, modify, verify, and interpret** code rather than simply recalling boilerplate syntax.

Your challenge must include:
1. **Problem Statement:** What must the student build, modify, test, or compare?
2. **Starting Code / Data:** What starter code, dataset loader, or architecture diagram is provided to the student?
3. **Deliverables:** What cell outputs, evaluation metrics, or plots must be visible in the final notebook?
4. **Reference Solution:** Clean, working code or a step-by-step implementation outline that another table can follow.
5. **Verification Steps:** How does the student confirm their implementation is correct (e.g., `model.summary()` checks, tensor shape assertions, loss thresholds)?
6. **Interpretation Prompt:** What 1–2 sentence conceptual explanation must accompany the output?
7. **Marking Rubric:** Clear point distribution for code correctness, verification checks, and written explanations.

*Scope check:* Keep the task tightly focused. It should take a student **15–20 minutes** to complete as one component of a multi-question coding exam.

---

## 3. Quality & Alignment Checklist

Before trading your draft for peer review, verify that your submission satisfies these quality standards:

| Check Item | Verified? |
|---|:---:|
| The two concept questions evaluate understanding without requiring code execution. | [ ] |
| The Colab task requires actual implementation, modification, or verification. | [ ] |
| The concept questions and coding task test different aspects (no duplicate prompts). | [ ] |
| All content falls strictly within the core covered syllabus (no out-of-scope topics). | [ ] |
| Every question includes an explicit, unambiguous model answer and grading rubric. | [ ] |
| Manual arithmetic is minimal, fast, and does not require a calculator. | [ ] |
| The coding challenge is realistic to complete within 15–20 minutes in Colab. | [ ] |

---

## 4. Peer Review Exchange

Trade your completed drafts with your paired table to stress-test your questions:

* **Tables 1 → 2 → 3 → 1** *(Optimization & Foundations)*
* **Tables 4 ↔ 5** *(Dense Neural Networks)*
* **Tables 6 → 7 → 8 → 6** *(Convolutional Neural Networks)*

### Reviewer Instructions

Read the other table's questions and evaluate them against these criteria:
- **Solvability:** Can you solve the concept questions using only the course material provided?
- **Clarity:** Is the prompt free of ambiguous phrasing or hidden assumptions?
- **Feasibility:** For the coding task, are the starter code, input shapes, and expected deliverables clearly specified?
- **Rubric Precision:** Would two different teaching assistants award the same mark using the provided grading guide?

Return your written feedback to the authoring table, and make necessary revisions before submitting.

---

## 5. Final Submission Instructions

Submit **one email per table** before the end of Round 4. Designate one member to send the email with all four table members CC'd and listed by name in the body.


Use the template below directly in the email body, or attach a Markdown document (`.md`) or completed Colab notebook (`.ipynb`):

```text
Round 4 — Question Bank Contribution

Table Number: 
Topic Code: 
Table Members: [Name 1], [Name 2], [Name 3], [Name 4]

============================================================
A. ESSENTIAL COMPETENCIES
============================================================
1. [Concept/Skill] — Source: [Theory/Activity section]
2. [Concept/Skill] — Source: [Theory/Activity section]
3. [Concept/Skill] — Source: [Theory/Activity section]
4. [Concept/Skill] — Source: [Theory/Activity section]
5. [Concept/Skill] — Source: [Theory/Activity section]

============================================================
B. CLOSED-BOOK QUESTION 1 (Part 1 Exam)
============================================================
Question:
Model Answer:
Marking Rubric:
Curriculum Reference:

============================================================
C. CLOSED-BOOK QUESTION 2 (Part 1 Exam)
============================================================
Question:
Model Answer:
Marking Rubric:
Curriculum Reference:

============================================================
D. COLAB CODING CHALLENGE (Part 2 Exam)
============================================================
Task Description:
Starter Code / Context Provided:
Expected Notebook Outputs:
Reference Solution Code / Outline:
Verification Checks:
Interpretation Prompt:
Marking Rubric:
Curriculum Reference:

============================================================
E. PEER REVIEW SUMMARY
============================================================
Reviewed by: Table [Number]
Key improvement implemented after review:
```

---

## What Happens Next

1. **Exam Construction:** Questions meeting course standards will be selected directly to form at least 50% of the morning and afternoon exam papers.
2. **Question Bank Release:** The reviewed, compiled question bank will be published to the entire class.
