# Section 7 — Padding, stride and pooling

*Prepared from the coding contribution of Table 7 members. Reviewed for technical accuracy and readability. Worked solutions are included.*

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Test four `VALID`/`SAME` convolution settings, compare output shapes, and verify when their values agree. Then inspect three CNNs. **Correction:** In the original two-convolution/two-pool architecture, changing *only* Conv1 to `SAME` still gives a 6×6×32 final map, **not** 7×7×32. Use `SAME` in both Conv layers to obtain 7×7×32 with the specified pooling.

## Compare padding and stride

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(_, _),(x_test_raw, _)=keras.datasets.mnist.load_data()
image_batch=x_test_raw[:1].astype('float32')[...,None]/255.
vertical_kernel=np.array([[-1.,1.],[-1.,1.]],dtype='float32').reshape(2,2,1,1)
results={}
for padding,stride in [('VALID',1),('SAME',1),('VALID',2),('SAME',2)]:
    conv=tf.nn.conv2d(image_batch,vertical_kernel,strides=stride,padding=padding)
    pool=tf.nn.max_pool2d(conv,ksize=2,strides=2,padding='VALID')
    results[(padding,stride)]=(conv.numpy(),pool.numpy())
    print(padding,stride,'conv',tuple(conv.shape[1:3]),'pool',tuple(pool.shape[1:3]))
assert results[('VALID',1)][1].shape[1:3]==(13,13)
assert results[('SAME',1)][1].shape[1:3]==(14,14)
assert results[('VALID',2)][1].shape[1:3]==(7,7)
assert results[('SAME',2)][1].shape[1:3]==(7,7)
np.testing.assert_allclose(results[('VALID',2)][0],results[('SAME',2)][0],rtol=0,atol=1e-6)
padded=tf.pad(image_batch,[[0,0],[0,1],[0,1],[0,0]])
conv_explicit=tf.nn.conv2d(padded,vertical_kernel,strides=1,padding='VALID').numpy()
np.testing.assert_allclose(conv_explicit,results[('SAME',1)][0],rtol=0,atol=1e-6)
print('Convolution padding equivalence tests passed.')
```

## Compare three CNN architectures

```python
def make_cnn(pad1,pad2):
    return keras.Sequential([
        keras.Input(shape=(28,28,1)),
        layers.Conv2D(32,2,padding=pad1,activation='relu'),
        layers.MaxPooling2D(2),
        layers.Conv2D(32,2,padding=pad2,activation='relu'),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(256,activation='relu'),
        layers.Dense(10,activation='softmax')])

architectures={
    'baseline VALID/VALID':make_cnn('valid','valid'),
    'change ONLY first to SAME':make_cnn('same','valid'),
    'change BOTH to SAME':make_cnn('same','same')}
for name,model in architectures.items():
    print(name,'params:',model.count_params(),
          'Flatten length:',next(l for l in model.layers if isinstance(l,layers.Flatten)).output.shape[-1])
assert architectures['baseline VALID/VALID'].count_params()==302026
assert architectures['change ONLY first to SAME'].count_params()==302026
assert architectures['change BOTH to SAME'].count_params()==408522
print('Corrected parameter counts verified.')
```

## Interpret

Convolution filter parameters depend on kernel height × kernel width × input channels × output channels (plus biases), not image width. But a change in later feature-map size can change the number of inputs to Flatten→Dense. Here the first padding change **alone** is absorbed by downstream valid pooling. Only the third version reaches 7×7×32 before Flatten and thus 401,664 parameters in Dense(256), versus 295,168 in the first two.
