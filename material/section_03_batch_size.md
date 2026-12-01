# Section 3 — Full-batch and mini-batch optimization

*Prepared from the coding contribution of Table 3 members. Reviewed for technical accuracy and readability. Worked solutions are included.*

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Fit the same one-neuron regression model for 10 epochs with full batch `320` and mini-batch `32`. Predict the number of optimizer steps in each run, compare final weight/bias, and explain why different batch sizes lead to different progress within the same number of epochs. The **exact step counts** are verified; measured MSE varies and is not judged by a brittle threshold.

## Training and optimizer-step comparison

```python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
N = 320
x_raw = rng.standard_normal((N,1)).astype('float32')
x = (x_raw-x_raw.mean())/x_raw.std()
y = 2*x + 1 + .05*rng.standard_normal((N,1)).astype('float32')

def build_model():
    return tf.keras.Sequential([tf.keras.Input(shape=(1,)),
         tf.keras.layers.Dense(1,kernel_initializer='zeros',bias_initializer='zeros')])

def experiment(batch_size):
    tf.keras.utils.set_random_seed(42)
    model=build_model()
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=.05),loss='mse')
    history=model.fit(x,y,epochs=10,batch_size=batch_size,verbose=0)
    final_mse=float(model.evaluate(x,y,verbose=0))
    w,b=model.layers[-1].get_weights()
    return dict(model=model,history=history,steps=int(model.optimizer.iterations.numpy()),
                mse=final_mse,w=float(w[0,0]),b=float(b[0]))

full=experiment(320)
mini=experiment(32)
for label,r in [('Full batch',full),('Mini batch',mini)]:
    print(f'{label:12} steps={r["steps"]:3d} final MSE={r["mse"]:.5f} w={r["w"]:.3f} b={r["b"]:.3f}')
assert full['steps']==10 and mini['steps']==100
print('Exact step counts verified.')
```

## Supplied plot

Each epoch uses all 320 training observations once. The minibatch case performs ten updates *within* each epoch instead of one.

## Supplied training-loss curves

```python
plt.figure(figsize=(7,4))
plt.plot(range(1,11),full['history'].history['loss'],label='Batch 320 — 10 updates total',marker='o')
plt.plot(range(1,11),mini['history'].history['loss'],label='Batch 32 — 100 updates total',marker='o')
plt.xlabel('Epoch');plt.ylabel('Training mean squared error')
plt.title('Batch size changes optimizer steps per epoch');plt.legend();plt.grid(alpha=.25)
plt.show()
```

## Interpret

For 320 observations, `ceil(320/320)=1` and `ceil(320/32)=10` updates per epoch, giving 10 and 100 steps over ten epochs. The mini-batch model may approach the true coefficients faster *in epochs* here because it updates ten times more often. This is not a universal proof that mini-batches always win in time or final accuracy.
