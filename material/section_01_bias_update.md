# Section 1 — Bias update in a binary classifier

*Prepared from the coding contribution of Table 1 members. Reviewed for technical accuracy and readability. Worked solutions are included.*

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Given six observations and one sigmoid neuron, restore the missing bias-gradient update. Explain why the bias gets a gradient even though it has no separate feature column. Check the loss before and after **40 completed updates**. The original expected `<0.45` threshold at 40 updates was wrong; the correct post-update loss is approximately `0.5081`.

## Training loop and bias-gradient verification

```python
import numpy as np
import matplotlib.pyplot as plt

data = np.array([[0,0,0], [1,0,0], [0,1,0], [1,1,0], [2,0,1], [0,2,1]], dtype=float)
X, y = data[:, :2], data[:, 2]
w = np.zeros(2); b = 0.0; eta = 0.5
loss_history = []

def loss_for(w, b):
    z = X @ w + b
    # Stable binary-cross-entropy directly from the logits
    return float(np.mean(np.logaddexp(0.0, z) - y*z))

initial_loss = loss_for(w,b)
for step in range(40):
    z = X @ w + b
    p = 1.0 / (1.0 + np.exp(-z))
    dz = p - y
    dw = np.mean(dz[:, None] * X, axis=0)
    db = float(np.mean(dz))  # SAME batch / old parameter state
    w = w - eta*dw
    b = b - eta*db
    loss_history.append(loss_for(w,b))

print('Initial loss:', round(initial_loss, 6))
print('Final POST-update loss:', round(loss_history[-1], 6))
print('Weights:', np.round(w,4), 'bias:',round(b,4))
assert loss_history[-1] < initial_loss
np.testing.assert_allclose(loss_history[-1], 0.5080714914822829, rtol=0, atol=1e-8)
print('Verified: corrected final loss.')
```

## Single-example reasoning

When `x₁=2`, `x₂=1`, `y=1` and all parameters are initially zero, `p=0.5`, so the bias gradient is `p−y=−0.5`. With learning rate `0.1`, the new bias is `+0.05`. The derivative `∂z/∂b=1` because the bias adds to the logit directly.

## Single-example bias update

```python
x1,x2,yt = 2.,1.,1.
w1=w2=b0=0.; eta_single=.1
z = x1*w1+x2*w2+b0
p = 1/(1+np.exp(-z))
db = p-yt
bnew = b0 - eta_single*db
print('Bias gradient:',db,'new bias:',bnew)
np.testing.assert_allclose([db,bnew],[-0.5,0.05])
```

## Supplied visualization

Observe whether loss falls consistently; producing plotting syntax is not an assessment objective.

## Supplied loss curve

```python
plt.figure(figsize=(7,4))
plt.plot(range(1,41),loss_history)
plt.xlabel('Completed updates')
plt.ylabel('Mean binary cross-entropy')
plt.title('One sigmoid neuron learns by updating two weights and a bias')
plt.grid(alpha=0.25)
plt.show()
```

## Interpret

A bias is equivalent to a weight on a fixed input of 1, so it receives a gradient of the mean of `p−y`. Training on these six examples does not guarantee a zero loss: the example patterns are not perfectly separated by this simple decision rule.
