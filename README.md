<!-- # This Week in Brief

> [!NOTE]  
> - Week 8: Monday 07.12.2026: Neural Network **Project**, Room MMC223, 09.00 - 16.00
> - Week 8: **Thursday** 10.12.2026: Neural Network **Exam**

---

### Topics

- **Looped Transformers:** Explore the idea of reusing a Transformer block across repeated computation steps and how this differs from stacking separate blocks.
- **Large Language Models:** Follow an end-to-end inference pipeline: load a model and tokenizer, prepare a prompt, convert text to tokens, generate a response, and decode the output.
- **Tiny-2.1 Jigsaw:** Demonstrate our model variants, prepare expert explanations, and connect the components into one complete Transformer pipeline.
- **Exam preparation:** Identify essential ideas from our earlier neural-network theory and labs, then propose questions and solutions for the exam.



----

### Morning

- [Looped Transformers](./material/looped-transformers.md)
- [Jigsaw Round 1: Share Our Tiny-2.1 Variants](./material/round1.md)
- [Jigsaw Round 2: Become Transformer Experts](./material/round2.md)

<img src="./material/img/self-assesment.png" width="50%">

----

### Afternoon:

- Jigsaw Round 3: Teach and Reconstruct the Transformer
  - [Round 3: Peer Teaching Guide](./material/round3.md)
  - [Round 3: Complete Transformer Group Activity](./material/round3_activity.md)
- [Jigsaw Round 4: We Design Our Exam](./material/round4.md)

---

<details>
<summary><b>Links used in Session</b></summary>

### 1) Transformers & Looped Transformers
* **Open & Flagship Model Releases**
  * [Inkling 2 Mini — Thinking Machines Lab](https://thinkingmachines.ai/news/inkling-2-mini/)
  * [GLM-5.4 Documentation — Z.ai](https://docs.z.ai/guides/llm/glm-5.4)
  * [GLM-5.4 Notes — Simon Willison](https://simonwillison.net/2026/Nov/23/glm-54/)
  * [Loop Transformers: Thinking Deeper Without Getting Bigger (GLM-5.4 & Inkling 2 Mini) — Aman Anand on DEV](https://dev.to/amananandrai/loop-transformers-thinking-deeper-without-getting-bigger-glm-54-inkling-2-mini-501m)
* **Commercial Reporting & Overviews**
  * [OpenAI Astra & Recurrent Depth Report — *The Information*](https://www.theinformation.com/articles/secret-technique-behind-openais-astra-model-sparks-security-concerns)
  * [GPT-6 Astra, Looped Transformers, and Hidden Reasoning — Sebastian Raschka](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)
* **Research**
  * [Hyperloop Transformers (Zeitoun, Torroba-Hennigen & Kim, 2026)](https://arxiv.org/html/2604.21254v2)
* Transformer Explainer
  * https://poloclub.github.io/transformer-explainer/
  * https://github.com/poloclub/transformer-explainer/
* An annotated implementation of the Transformer paper.
  * https://github.com/harvardnlp/annotated-transformer/
  * https://nlp.seas.harvard.edu/annotated-transformer/
* Demystifying attention: https://youtu.be/eMlx5fFNoYc

### 2) Language Modeling from Scratch
* **Book, Notebooks & Video Playlist**
  * [Book Record — Metropolia Finna Library](https://metropolia.finna.fi/Record/nelli15.35136342700041)
  * [Code & Notebooks — `rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch)
  * [Video Playlist (YouTube)](https://www.youtube.com/playlist?list=PLBwE3Q2KZ4kM)
* **Stanford CS336 (Spring 2025)**
  * [Course Website — Stanford CS336 (Spring 2025)](https://cs336.stanford.edu/spring2025/)
  * [Lecture Code & Scripts — `stanford-cs336/lectures`](https://github.com/stanford-cs336/lectures)
  * [Executable Lecture Tracer — `percyliang/edtrace`](https://github.com/percyliang/edtrace/)

### 3) A Reasoning Model (From Scratch)
  * [Book Record — Metropolia Finna Library](https://metropolia.finna.fi/Record/nelli15.5860000000794506)
  * [Code & Notebooks — `rasbt/LLMs-from-scratch`](https://github.com/rasbt/reasoning-from-scratch)
  * [Video Playlist (YouTube)](https://www.youtube.com/playlist?list=PLfrHAQCRxtUs)

</details>

----

<details>
<summary><b>Deep Learning Resources</b></summary>


### Courses

* **Hands-On Deep Learning (15.773)** — *MIT Sloan / OpenCourseWare*
  * Covers practical model building, CNNs, Transformers, and GenAI.
  * [Course Portal](https://ocw.mit.edu/courses/15-773-hands-on-deep-learning-spring-2024/) · [YouTube Lectures](https://www.youtube.com/playlist?list=PLUl4u3cNGP60YyhMjYmXuVmX562QcClSp)

* **Applications of Deep Neural Networks (T81-558)** — *Jeff Heaton (Washington University in St. Louis)*
  * Practical, code-first introduction updated regularly with PyTorch and Keras examples.
  * [GitHub Repository & Notebooks](https://github.com/jeffheaton/t81_558_deep_learning)

* **Introduction to Deep Learning (STAT 157)** — *Alex Smola & Mu Li (UC Berkeley)*
  * Practical and mathematical deep learning foundations tied directly to the *D2L* textbook.
  * [Course Website](https://c.d2l.ai/berkeley-stat-157/) · [STAT 157 Video Playlist](https://www.youtube.com/playlist?list=PLZSO_6-bSqHQHBCoGaObUljoXAyyqhpFW) · [Smola Crash Course Playlist](https://www.youtube.com/playlist?list=PLZSO_6-bSqHQsDaBNtcFwMQuJw_djFnbd)


### Recommended Textbooks & Code

* **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)**  
  *Author: Aurélien Géron*
  * [Metropolia Finna E-Book](https://metropolia.finna.fi/Record/nelli15.41704215400041) · [GitHub Code](https://github.com/ageron/handson-ml3) · [Interactive Google Colab](https://colab.research.google.com/github/ageron/handson-ml3/)

* **Deep Learning with Python (3rd Edition — Keras 3)**  
  *Authors: François Chollet & Matthew Watson*
  * [Free Web Version](https://deeplearningwithpython.io/) · [GitHub Notebooks](https://github.com/fchollet/deep-learning-with-python-notebooks) · [Metropolia Finna Access](https://metropolia.finna.fi/Record/nelli15.4100000012909313)

* **Dive into Deep Learning (D2L.ai)**  
  *Authors: Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola*
  * An interactive, multi-framework book with implementations in PyTorch, JAX, and TensorFlow.
  * [Interactive Online Book](https://d2l.ai/) · [Full PDF](https://d2l.ai/d2l-en.pdf) · [GitHub Repository](https://github.com/d2l-ai/d2l-en)

* **Deep Learning from Scratch: Building with Python from First Principles**  
  *Author: Seth Weidman*
  * Excellent for understanding backpropagation and layer mathematics by building a framework purely with NumPy before moving to PyTorch.
  * [Metropolia Finna E-Book](https://metropolia.finna.fi/Record/nelli15.4100000009347178) · [GitHub Code](https://github.com/SethHWeidman/DLFS_code)

</details> -->

<!-- To avoid overcrowding and provide a better exam environment, exams will be organized into two groups, with a maximum of 16 students in the room at a time. Students will be assigned to groups pseudo-randomly. One group will take the exam in the morning and the other in the afternoon. Group assignments will be communicated next week.  -->


<!-- 

- **ML workflow part 2**: book: Hands-On Machine Learning with Scikit-Learn and PyTorch, By Aurélien Géron
  - https://colab.research.google.com/github/ageron/handson-ml3/blob/main/
  - https://github.com/ageron/handson-ml3
-->

<!-- 

> [!NOTE]  
> Highlights information that users should take into account, even when skimming.

> [!TIP]
> Optional information to help a user be more successful.

> [!IMPORTANT]  
> Crucial information necessary for users to succeed.

> [!WARNING]  
> Critical content demanding immediate user attention due to potential risks.

> [!CAUTION]
> Negative potential consequences of an action. 

-->