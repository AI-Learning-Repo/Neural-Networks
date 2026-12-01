# Section 4 — Reusable dense networks

*Prepared from the coding contribution of Table 4 members. Reviewed for technical accuracy and readability. Worked solutions are included.*

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Generalize a fixed MNIST model into `build_dnn(input_shape, hidden_units)`. Determine the parameter count independently and verify architecture shapes. The original code relied on an external CIFAR-10 Parquet mirror and ran three full trainings; the reviewed core uses Keras data loading, verifies both shapes, and trains only a small MNIST example. The CIFAR-10 loader is **optional** for longer exploration.

## Reusable model builder and parameter checks

```python
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)

def build_dnn(input_shape, hidden_units, name='DNN'):
    x_in=keras.Input(shape=input_shape)
    x=layers.Flatten()(x_in)
    for i,units in enumerate(hidden_units,1):
        x=layers.Dense(units,activation='relu',name=f'Hidden_{i}')(x)
    y=layers.Dense(10,activation='softmax',name='Classes')(x)
    return keras.Model(x_in,y,name=name)

def expected_params(input_shape, hidden_units):
    m=math.prod(input_shape); n=0
    for units in list(hidden_units)+[10]:
        n += m*units+units
        m=units
    return n

mnist_model=build_dnn((28,28),[256,256],'MNIST_DNN')
cifar_model=build_dnn((32,32,3),[256,256],'CIFAR_DNN')
cifar_shallow=build_dnn((32,32,3),[256],'CIFAR_shallow')
for m,shape,widths in [(mnist_model,(28,28),[256,256]),
                        (cifar_model,(32,32,3),[256,256]),
                        (cifar_shallow,(32,32,3),[256])]:
    predicted=expected_params(shape,widths)
    print(m.name,'output',m.output_shape,'parameters',m.count_params(),'independent check',predicted)
    assert predicted == m.count_params()
assert mnist_model.count_params()==269322
assert cifar_model.count_params()==855050
assert cifar_shallow.count_params()==789258
print('Model-build and parameter checks passed.')
```

## Optional small training run

Use standard MNIST loading; no need to download the larger CIFAR-10 dataset just to verify shapes or parameter counts.

## Optional short MNIST training run

```python
(x_all,y_all),(x_test,y_test)=keras.datasets.mnist.load_data()
xtrain=x_all[:6000].astype('float32')/255.
ytrain=y_all[:6000]
xval=x_all[6000:7000].astype('float32')/255.
yval=y_all[6000:7000]
small=build_dnn((28,28),[128,64],'Small_MNIST')
small.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
history=small.fit(xtrain,ytrain,validation_data=(xval,yval),epochs=2,batch_size=128,verbose=2)
small.summary()
print('Validation accuracy:',float(small.evaluate(xval,yval,verbose=0)[1]))
```

## Extended practice (optional)

If the CIFAR-10 download is available, use `(xc,yc),_ = keras.datasets.cifar10.load_data()` and reshape `yc` to `(N,)`. Build two Dense models with `[256]` and `[256,256]`; compare parameter counts and performance with identical splits and training settings. No accuracy threshold is promised.

## Interpret

Flatten makes 784 versus 3072 input features. Most weights can sit in the first Dense layer. More hidden layers add representational stages, but do not by themselves guarantee better test accuracy. TensorFlow/Keras versions can display slightly different summary formatting while preserving the same layer shapes and counts.
