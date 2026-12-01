# Section 6 — Inspecting CNN feature maps

*Prepared from the coding contribution of Table 6 members. Reviewed for technical accuracy and readability. Worked solutions are included.*

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Keep the same Fashion-MNIST convolutional architecture while separating each convolution from ReLU. Verify the total parameter count. Inspect a location in both Conv layers and reconstruct its value using the actual learned kernel and bias. A short training run provides example learned weights; accuracy is not a pass/fail threshold.

## Prepare Fashion-MNIST and build the CNN

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x_raw,y_train),(x_test_raw,y_test)=keras.datasets.fashion_mnist.load_data()
x_train=x_raw.astype('float32')[...,None]/255.
x_test=x_test_raw.astype('float32')[...,None]/255.

inp=keras.Input(shape=(28,28,1))
x=layers.Conv2D(32,2,name='Conv_1')(inp)
x=layers.ReLU(name='ReLU_1')(x)
x=layers.MaxPooling2D(2,name='Pool_1')(x)
x=layers.Conv2D(32,2,name='Conv_2')(x)
x=layers.ReLU(name='ReLU_2')(x)
x=layers.MaxPooling2D(2,name='Pool_2')(x)
x=layers.Flatten()(x)
x=layers.Dense(256,activation='relu')(x)
out=layers.Dense(10,activation='softmax')(x)
model=keras.Model(inp,out)
model.summary()
assert model.count_params()==302026
assert model.get_layer('Conv_1').output.shape==(None,27,27,32)
assert model.get_layer('Pool_1').output.shape==(None,13,13,32)
assert model.get_layer('Conv_2').output.shape==(None,12,12,32)
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
model.fit(x_train[:6000],y_train[:6000],epochs=1,batch_size=128,verbose=2)
print('Subset-trained model; full training is optional.')
```

## Inspect feature maps and verify individual outputs

```python
probe=keras.Model(model.inputs,[model.get_layer(k).output for k in
    ('Conv_1','ReLU_1','Pool_1','Conv_2')])
img=x_test[0:1]
conv1,relu1,pool1,conv2=probe.predict(img,verbose=0)
W1,b1=model.get_layer('Conv_1').get_weights()
W2,b2=model.get_layer('Conv_2').get_weights()
f=3;g=0
v1=np.sum(img[0,:2,:2,0]*W1[:,:,0,f])+b1[f]
np.testing.assert_allclose(v1,conv1[0,0,0,f],rtol=1e-4,atol=1e-5)
np.testing.assert_allclose(max(v1,0.),relu1[0,0,0,f],rtol=1e-4,atol=1e-5)
patch3d=pool1[0,:2,:2,:]
channel_contributions=np.sum(patch3d*W2[:,:,:,g],axis=(0,1))
v2=channel_contributions.sum()+b2[g]
np.testing.assert_allclose(v2,conv2[0,0,0,g],rtol=1e-4,atol=1e-5)
assert channel_contributions.shape==(32,)
print('Conv1 manual / model:',v1,conv1[0,0,0,f])
print('Conv2 manual / model:',v2,conv2[0,0,0,g])
print('Per-channel contributions:',channel_contributions.shape)
print('Both manual checks passed.')
```

## Interpret

A single standard filter spans all incoming channels, sums their contributions and adds *one bias* to produce *one* value at each position. The **same weights** apply to every image location; the values change because the local image patches change. Separate ReLU layers have no trainable parameters.
