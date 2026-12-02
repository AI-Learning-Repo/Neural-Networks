# Section 2 — Binary classification

**Core ideas:** class-0/class-1 labels, probabilities and odds, logit, sigmoid, thresholds, binary cross-entropy, and the difference from regression.

## Question 2.1 — Classification vs. Regression Outputs

**Question:** How does the final output of a binary classification model differ from the output of a regression model?

**Model answer:** A linear regression model outputs a continuous, unrestricted numerical value directly from its weighted sum, whereas a sigmoid-based binary classification model passes that score through a sigmoid activation to output an estimated probability strictly between $0$ and $1$ (representing the likelihood of class 1). (edited)

## Question 2.2 — Classification vs. Regression Outputs

**Question:** When turning a predicted probability into a final class prediction after training, what is the role of a classification threshold (such as 0.5)?

**Model answer:** A threshold (such as $0.5$) is applied after the forward pass to convert the continuous predicted probability into a discrete class decision (e.g., predicting class 1 if $p \ge 0.5$ and class 0 otherwise).

## Question 2.3 — Target Label Encodings

**Question:** In standard binary classification, what do the target labels $y = 1$ and $y = 0$ represent?

**Model answer:** $y = 1$ represents the positive class (the event of interest occurring), and $y = 0$ represents the negative class (the event not occurring, or the complement).

## Question 2.4 — Odds vs. Probabilities

**Question:** What is the difference between the probability of an event occurring and the odds of that event occurring?

**Model answer:** Probability ($p$) measures how likely an event is out of all possible outcomes (ranging from $0$ to $1$). Odds ($\frac{p}{1-p}$) compare the probability that the event happens directly against the probability that it does not happen (equal to $0$ at $p=0$, positive and finite for $0<p<1$, and tending to $+\infty$ as $p\to1$; the ratio is undefined at $p=1$). (edited)

## Question 2.5 — Odds vs. Probabilities

**Question:** If a binary classifier predicts a 20% probability ($p = 0.20$) for class 1, what are the odds in favor of class 1?

**Model answer:** $\text{Odds} = \frac{0.20}{1 - 0.20} = \frac{0.20}{0.80} = 0.25$ (or 1 to 4 in favor of class 1).

## Question 2.6 — Odds vs. Probabilities

**Question:** Why can't a linear weighted sum directly represent raw odds in a binary classifier?

**Model answer:** A linear weighted sum ($z = w_1x_1 + w_2x_2 + b$) can produce negative, zero, or positive numbers, whereas raw odds for $0<p<1$ must be strictly positive (greater than $0$). Log-odds span all real numbers $(-\infty, +\infty)$, matching the unrestricted output of a linear weighted sum. (edited)

## Question 2.7 — Logits

**Question:** Is a logit the natural logarithm of the predicted probability, or is it something else? Explain briefly.

**Model answer:** No, a logit is not $\ln(p)$. It is the natural logarithm of the odds: $\text{logit}(p) = \ln\left(\frac{p}{1 - p}\right)$. Dividing by $1 - p$ first converts probability into odds before taking the logarithm.

## Question 2.8 — Logits

**Question:** Why does a logit of $0$ correspond to a predicted probability of $0.5$?

**Model answer:** At $p = 0.5$, the event and its complement are equally likely, giving $\text{odds} = \frac{0.5}{0.5} = 1$. Since $\ln(1) = 0$, a logit of $0$ corresponds to a $50\%$ probability.

## Question 2.9 — Logits

**Question:** What range of numerical values can a logit take, and why is this useful for linear models?

**Model answer:** A logit can take any real number from $-\infty$ to $+\infty$. This allows a linear model to add weighted features freely without worrying about exceeding probability boundaries before sigmoid is applied.

## Question 2.10 — Sigmoid Activation

**Question:** Can a finite logit produce a sigmoid output of exactly $0$ or $1$? Why or why not?

**Model answer:** No. Because $e^{-z}$ is strictly positive for any finite real number $z$, the denominator $1 + e^{-z}$ is strictly greater than $1$, and the numerator is $1$. Thus, $p$ only approaches $0$ or $1$ asymptotically as $z \to \pm\infty$. In finite-precision software, extreme logits can nevertheless produce outputs rounded to exactly $0$ or $1$. (edited)

## Question 2.11 — Binary Cross-Entropy (BCE) Loss

**Question:** How does binary cross-entropy respond when a model makes a confident wrong prediction (for example, predicting $p = 0.99$ when the true label is $y = 0$)?

**Model answer:** BCE imposes a very large penalty that grows steeply toward infinity as the predicted probability approaches the wrong extreme (for example, predicting $p = 0.99$ when $y = 0$ yields $-\ln(1 - 0.99) = -\ln(0.01) \approx 4.6052$).

**Related coding practice:** Table 2 submitted concept checks but no Colab question. The shared practice pack therefore does **not** attribute a coding task to Table 2. Table 1's classifier bias-update coding guide is a suitable nearby practice activity.
