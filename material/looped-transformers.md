# Looped Transformers: Thinking Deeper Without Getting Bigger

## 1. From standard Transformers to looped Transformers

A language model predicts the next token by converting its input into numerical representations and transforming them through a sequence of layers. Each Transformer layer typically uses attention to combine information from the context and a feed-forward network to transform that information.

In a conventional Transformer, every layer normally has its own learned weights. A deeper model therefore generally needs more parameters if the layers have comparable sizes.

A **looped Transformer** changes this design by allowing the same learned layers to run several times. This is called **recurrent depth** or **weight sharing across depth**.

One common architecture has three parts:

- **Prelude:** prepares the initial internal representation.
- **Recurrent core:** repeatedly updates that representation using shared weights.
- **Coda:** prepares the final representation for next-token prediction.

![Standard and looped Transformer architectures](./img/01_architecture.svg)

### Stored layers versus executed layers

Consider a conventional model with 48 distinct layers. Compare it with a looped model containing 6 prelude layers, 12 recurrent layers and 6 coda layers.

| Component | Stored layers | Number of passes | Layer applications |
|---|---:|---:|---:|
| Prelude | 6 | 1 | 6 |
| Recurrent core | 12 | 3 | 36 |
| Coda | 6 | 1 | 6 |
| Total | 24 | — | 48 |

The calculation is simply:

**Executed depth = prelude layers + (core layers × passes) + coda layers**

Both models execute 48 layer applications, but the looped model stores only 24 distinct Transformer layers. This does not imply exactly half the total parameters, because embeddings, output heads and other components also contribute.

A pass means one complete execution of the shared core. Three passes include the first execution, not three additional repetitions.

## 2. How can the same layers do different work?

Imagine repeatedly applying the same editing process to a draft. The process remains the same, but the draft changes each time.

A recurrent core behaves similarly: it processes an internal numerical representation, produces an updated representation and uses that result in the next pass. Its weights remain fixed during ordinary inference.

**Updated state = shared core(current state)**

The first pass receives an initial representation; subsequent passes receive the representation produced by the previous pass. This is a simplified description, not a complete implementation equation.

![Recurrent core and state updates](./img/02_recurrent_core.svg)

The repeated computation occurs before the next token is predicted. This is sometimes called **latent reasoning**, because intermediate computations occur in numerical representations rather than necessarily appearing as written reasoning. These representations should not be interpreted as literal sentences or guaranteed logical steps.

### Why loop the middle layers?

A common approach retains separate input and output stages and repeats the middle block. This gives the architecture dedicated stages for preparing representations and converting them into predictions. The optimal placement is an empirical question, not a universal rule. Thinking Machines Lab reports stronger gains from middle-layer looping than last-layer looping in 27 of 28 evaluations in its comparison [4].

## 3. Making repeated computation effective

Reusing layers introduces design challenges. Repeated updates may become unstable, lose useful input information or fail to improve the representation. Models are therefore trained and designed to make recurrence useful.

| Technique | Intuition |
|---|---|
| Input injection | Reintroduce the original representation to keep relevant context available. |
| Learned gates | Control how much of the newly computed information changes the existing state. |
| Multiple residual streams | Maintain several channels of information and learn how to combine them. |
| Attention residuals | Learn how to combine outputs from earlier parts of the network. |
| KV-cache optimization | Reduce the memory needed to retain attention information during generation. |

Not every looped Transformer uses all these techniques. A simple recurrent core is enough to explain the architecture; these mechanisms are optional design choices.

A gate can be imagined as a dial between preserving the current state and adopting a new update. A KV cache stores information from previously processed tokens so that it need not all be recomputed during generation. Separate caches for repeated layer applications can increase memory usage, while carefully designed sharing may reduce it.

Training can also differ: some models learn recurrence from the beginning, while others introduce recurrence through continued training of an existing model.

## 4. Reasoning, knowledge and external tools

Consider two questions:

- A is connected to B, and B is connected to C. Can A reach C?
- What was the closing price of a particular stock today?

The first asks for a deduction from available information. Additional internal computation may help combine the relationships. The second depends on information that may not be available in the model's weights or input.

Repeated passes add computation without adding new learned weights. This can help a model use information it already has, but does not automatically supply missing facts. Knowledge is influenced by the training data, parameters, architecture and learning process.

![Internal computation and external tools](./img/03_reasoning_and_tools.svg)

External retrieval can supply information that is missing from the input or learned weights. A tool can also perform calculations or inspect code. The model still needs to interpret the results and check whether its answer is supported.

### Fixed versus variable recurrence

A fixed-loop model runs the core a predetermined number of times. A variable-loop model can support different numbers of passes, potentially allowing more computation for harder tasks. The loop count must be compatible with the training and inference design.

More passes do not guarantee greater accuracy. Improvements can level off or reverse, and the additional passes require computation. The number of internal passes and the number of generated reasoning tokens are separate dimensions.

## 5. The efficiency trade-off

| Property | Conventional Transformer | Looped Transformer |
|---|---|---|
| Learned weights | Usually distinct for each layer | Shared across repeated passes |
| Stored depth | Usually equal to executed depth | Can be smaller than executed depth |
| Computation per token | Depends on the layer stack | Increases with additional passes |
| Weight memory | Depends on unique parameters and precision | Can be lower at comparable executed depth |
| KV-cache memory | Depends on attention design | May grow with passes unless optimized |
| Latency | Hardware and workload dependent | Extra serial passes can increase latency |

Weight storage, arithmetic operations and memory traffic are different costs. Shared weights may reduce storage without reducing the work of executing layers. Whether a looped model is faster depends on hardware, cache behavior, sequence length and the number of output tokens required.

## 6. Research and real-world examples

Recurrent depth has a long research history. Universal Transformers (2018) explored repeated computation and adaptive depth [1]. Geiping et al. (2025) investigated scaling inference computation through hidden-state recurrence [2].

**Hyperloop Transformers (2026).** Zeitoun, Torroba-Hennigen and Kim studied learned connections between multiple residual streams in a looped architecture. Their experiments report competitive or better performance against depth-matched baselines with approximately half as many parameters [3]. This is an experimental result, not a general guarantee.

**Inkling 2 Mini (November 20, 2026).** Thinking Machines Lab released an open-weight model whose middle block runs three times. The 24 stored layers produce 48 layer applications. Its companion research model supports varying the number of passes [4, 5]. The reported results show benefits on some reasoning tasks, but these do not establish that all tasks benefit equally.

**GLM-5.4 (November 23, 2026).** Z.ai announced a looped model developed through continued training of GLM-5. The report describes gated updates and cache optimizations as part of the architecture [6]. This illustrates how recurrence can be introduced into a large existing model.

**GPT-6 Astra (reported architecture).** Media reporting discussed possible use of recurrent depth. Public commentary about this claim is not equivalent to an official architecture disclosure [7].

### Why internal reasoning matters for transparency

A model can perform useful computations that do not appear in written reasoning. More internal computation may therefore change what can be observed through generated explanations. However, shorter explanations alone do not demonstrate that a model is less safe or less monitorable. The effect remains an active research question [4].

## 7. Key takeaways

- Looped Transformers reuse learned layers to increase executed depth.
- Each pass can produce a different representation despite using the same weights.
- Recurrent depth may improve parameter efficiency and performance on some tasks.
- Additional passes require computation and do not automatically provide new facts.
- The benefits depend on training, architecture, task and hardware.

**Core idea:** A model can perform more computation without storing a new set of weights for every computational step.

## References

1. Dehghani et al. (2018), [Universal Transformers](https://arxiv.org/abs/1807.03819).
2. Geiping et al. (2025), [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171).
3. Zeitoun, Torroba-Hennigen & Kim (2026), [Hyperloop Transformers](https://arxiv.org/html/2604.21254v2).
4. Thinking Machines Lab (2026), [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/).
5. Thinking Machines Lab (2026), [Inkling 2 Mini model card](https://thinkingmachines.ai/model-card/inkling-2-mini/).
6. Z.ai (2026), [GLM-5.4](https://z.ai/blog/glm-5.4?lang=en).
7. Raschka (2026), [GPT-6 Astra, Looped Transformers, and Hidden Reasoning](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and).


<!-- 

---

- **Reported commercial adoption (OpenAI Astra):** In September 2026, [*The Information*](https://www.theinformation.com/articles/secret-technique-behind-openais-astra-model-sparks-security-concerns) reported, citing inside sources, that OpenAI's Astra model uses recurrent depth / looped transformers—sparking debate over whether internal loops reduce reasoning transparency. While OpenAI did not officially confirm the architecture (and disputed claims of unbounded depth), [Sebastian Raschka's September 2026 analysis](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and) explains the underlying looped-transformer mechanics and argues that shorter visible chains of thought do not necessarily imply hidden reasoning.
- **Open-weight adoption (Inkling 2 Mini):** Released in November 2026 by Thinking Machines Lab, [**Inkling 2 Mini**](https://thinkingmachines.ai/news/inkling-2-mini/) loops its middle 12 layers three times (turning 24 stored layers into 48 executed layers). Thinking Machines Lab reports strong reasoning and coding results, stating that it leads open-weights models under 100B total parameters on benchmarks such as DeepSWE v1.1 and Vals Index v2.2.
- **Flagship continued-training adoption (GLM-5.4):** Also released in November 2026, Z.ai's [**GLM-5.4**](https://docs.z.ai/guides/llm/glm-5.4) converts a ~750B pre-trained base into a Loop Transformer by running 28 middle layers twice (106 total layer passes from 78 stored layers). Z.ai claims intelligence comparable to 2T–3T parameter models (roughly one-third the weights), though independent frontier benchmarks and open weights are not yet available—a point also reflected in [Simon Willison's November 23 hands-on notes](https://simonwillison.net/2026/Nov/23/glm-54/), which document early API access and informal tests alongside Inkling 2 Mini.
- **Recommended overviews:** For accessible walkthroughs connecting these recent architectures and releases, see [Aman Anand's review on DEV](https://dev.to/amananandrai/loop-transformers-thinking-deeper-without-getting-bigger-glm-54-inkling-2-mini-501m) and [Sebastian Raschka's article](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and).
- **Reasoning vs. knowledge (why tools remain essential):** Looping increases computation and improves multi-step reasoning, but it does not allow fixed weights to memorize more facts. To close this knowledge gap efficiently, looped models like Inkling 2 Mini rely on external search and tools—combining parameter-efficient internal reasoning with up-to-date external evidence.

-->