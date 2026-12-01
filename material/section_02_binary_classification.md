# Section 2 — Binary classification

*Prepared from the submission of Table 2 members; related short questions have been combined.*

**Core ideas:** class-0/class-1 labels, probabilities and odds, logit, sigmoid, thresholds, binary cross-entropy, and the difference from regression. The original eleven short questions are preserved below as grouped checks.

## Question 2.1 — Regression output or binary-classification output? 

**Question:** What does each model typically output: (i) a one-neuron linear regression model and (ii) a one-neuron sigmoid classifier? What does a threshold of `0.5` do?

**Model answer:** Linear regression predicts a continuous numerical value (without a bound imposed by the output activation). A sigmoid classifier produces `p = P(class 1 | input)` between 0 and 1 for a finite logit. Applying a `0.5` threshold converts that probability into a class decision, for example `p ≥ 0.5 → class 1`; a threshold is a decision rule, not part of gradient calculation itself.

## Question 2.2 — What are labels and odds? 

**Question:** What do binary labels `0` and `1` mean? Distinguish probability from odds, and interpret `p=0.20`.

**Model answer:** Labels identify the two categories: usually 1 is the positive class/event and 0 its complement. Probability is `p` (between 0 and 1). Odds in favor are `p/(1-p)` (nonnegative, with finite positive values for 0<p<1). At `p=0.20`, odds are `0.20/0.80=0.25`, or **1 to 4**. That small calculation is **optional practice**.

## Question 2.3 — Logit versus probability 

**Question:** Is a logit `ln(p)`? Why is a logit of zero neutral? Why can a linear weighted sum represent log-odds but not raw odds directly?

**Model answer:** No: `logit(p) = ln(p/(1−p))`, the logarithm of the **odds**, not the logarithm of `p`. At `p=0.5`, odds equal 1 and log-odds equal `ln(1)=0`. A weighted sum can be any real number, matching log-odds; raw odds must be nonnegative and cannot be modeled by an unrestricted linear output without a transformation. For 0<p<1, the logit ranges over all real numbers.

## Question 2.4 — Sigmoid's range 

**Question:** Can a finite real logit produce sigmoid probability **exactly** 0 or 1?

**Model answer:** No. Mathematically, for finite `z`, `sigmoid(z)=1/(1+exp(-z))` lies strictly between 0 and 1. It approaches the boundaries as `z` becomes very large in magnitude. In finite-precision software, extreme values can round to exact 0 or 1; that numerical effect does not change the mathematical statement.

## Question 2.5 — Confidently wrong binary predictions 

**Question:** A binary classifier predicts `p=0.99` for class 1, but the true label is `y=0`. Explain what binary cross-entropy does and why.

**Model answer:** Binary cross-entropy penalizes low probability assigned to the **true** class. Here the probability of true class 0 is `1−p=0.01`, so the loss is large (`−ln(0.01)≈4.605`, an **optional calculation**). As predicted probability of the wrong class approaches 1, BCE grows without bound in exact mathematics. This encourages the model to avoid confident wrong predictions.

**Related coding practice:** Table 2 submitted concept checks but no Colab question. The shared practice pack therefore does **not** attribute a coding task to Table 2. Table 1's classifier bias-update coding guide is a suitable nearby practice activity.
