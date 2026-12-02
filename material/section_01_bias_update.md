# Section 1 — Bias update in a binary classifier

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy the starter code into a code cell, complete the missing update, then run the single-example check and verification assertions.

## Coding task

**Topic:** Sigmoid neuron + BCE, one bias gradient fix


**Task Description:**
Starter code trains a sigmoid neuron but omits the bias gradient update. Add it so training reduces the loss to the expected value after 40 updates. (edited) Then verify against the hand-computed reference from Activity 2.

## Starter code

Replace the TODO in the starter code with the two lines under Reference Solution before running the verification assertions. The single-example check is run separately after training. (edited)

```python
import numpy as np
data = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[2,0,1],[0,2,1]], float)
X, y = data[:,:2], data[:,2]
w1, w2, b, eta = 0., 0., 0., 0.5
loss_history = []

for _ in range(40):
    z = X[:,0]*w1 + X[:,1]*w2 + b
    p = 1/(1+np.exp(-z))
    dz = p - y
    w1 -= eta*np.mean(dz*X[:,0])
    w2 -= eta*np.mean(dz*X[:,1])
    # TODO: bias update missing
    # Record loss after the completed update (edited)
    z = X[:,0]*w1 + X[:,1]*w2 + b
    loss_history.append(np.mean(np.logaddexp(0., z) - y*z))

print("Final loss:", loss_history[-1])
```

## Deliverables

D1: print("bias grad:", dz) for single-example case → must be -0.5 (edited)

D2: Full-loop Final loss: printed (expect ~0.5081 after 40 completed updates). (edited)

D3: Optional loss vs. update plot (plot not part of assessment) (edited)

D4: Assertions pass

## Reference solution

```python
# Add inside the loop (replacing the TODO):
db = np.mean(dz)
b -= eta*db

```

Optional visualization (plot not part of assessment) (edited):

```python
import matplotlib.pyplot as plt
plt.plot(range(1, len(loss_history) + 1), loss_history)
plt.xlabel("Update")
plt.ylabel("Binary cross-entropy loss")
plt.show()
```

```python
# Single-example check:
x1, x2, yt = 2., 1., 1.
w1 = w2 = b = 0.; eta = 0.1
z = w1*x1 + w2*x2 + b
p = 1/(1+np.exp(-z))
dz = p - yt
print("bias grad:", dz)                  # -0.5
b -= eta*dz
print("b:", b)                           # 0.05
```

## Verification assertions

```python
assert abs(dz - (-0.5)) < 1e-9           # V1: bias grad single-example
assert abs(b - 0.05) < 1e-9              # V2: bias after one update
assert np.isclose(loss_history[-1], 0.5080714914822829, rtol=0, atol=1e-8)  # V3: expected loss (edited)
assert np.sum(np.diff(loss_history) > 1e-6) <= 3   # V4: stable
```

## Interpret
- Q. For a single example, why is the bias gradient p - y with no extra factor, while dL/dw1 = (p-y)·x1? (edited)

- Answer: The bias multiplies a constant input of 1, so ∂z/∂b = 1 and the chain rule leaves only dz = p-y. For the full batch, the mean of these individual gradients is used. (edited)

**Curriculum Reference:**
 Activity 2
