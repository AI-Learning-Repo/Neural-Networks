# Section 5 — MNIST classification and early stopping

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Load and normalize MNIST, split the original training examples into 48,000 train and 12,000 validation, and reserve the independent 10,000 test images. Create `Flatten → Dense(128,ReLU) → Dense(10,softmax)`; use Adam, sparse categorical cross-entropy and `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`. Interpret the training and validation losses. Optionally plot the curves (plot not part of assessment). (edited) The maximum is 20 epochs; early stopping may or may not activate depending on training.

## Train with early stopping and evaluate

```python
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x_full,y_full),(x_test_raw,y_test)=keras.datasets.mnist.load_data()
x_full=x_full.astype('float32')/255.
x_test=x_test_raw.astype('float32')/255.
x_train,y_train=x_full[:48000],y_full[:48000]
x_val,y_val=x_full[48000:],y_full[48000:]
print('Train:',x_train.shape,y_train.shape)
print('Validation:',x_val.shape,y_val.shape)
print('Test:',x_test.shape,y_test.shape)
assert x_train.shape==(48000,28,28) and x_val.shape==(12000,28,28)

model=keras.Sequential([keras.Input(shape=(28,28)),layers.Flatten(),
                        layers.Dense(128,activation='relu'),
                        layers.Dense(10,activation='softmax')])
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
early=keras.callbacks.EarlyStopping(monitor='val_loss',patience=3,restore_best_weights=True)
history=model.fit(x_train,y_train,validation_data=(x_val,y_val),
                  batch_size=128,epochs=20,callbacks=[early],verbose=2)
model.summary()
print('Parameter count:',model.count_params())
assert model.count_params()==101770
loss,acc=model.evaluate(x_test,y_test,verbose=0)
print('Test loss:',round(loss,4),'Test accuracy:',round(acc,4))
```

## Supplied visualization

A model can keep reducing training loss even after validation loss stops improving.

## Optional learning curves (plot not part of assessment) (edited)

```python
plt.figure(figsize=(7,4))
epochs = range(1, len(history.history['loss']) + 1)  # (edited)
plt.plot(epochs, history.history['loss'],label='Training loss')
plt.plot(epochs, history.history['val_loss'],label='Validation loss')
plt.xlabel('Epoch');plt.ylabel('Cross-entropy loss')
plt.title('MNIST DNN learning curves');plt.legend();plt.grid(alpha=.25)
plt.show()
print('Best validation epoch:',1+int(__import__('numpy').argmin(history.history['val_loss'])))
print('Epochs run:',len(history.history['loss']))
```

## Interpret

Training samples update weights; validation monitors training and can determine stopping; test remains separate for final evaluation. Sparse categorical cross-entropy is appropriate here because class labels are encoded as integers rather than one-hot vectors. (edited) `restore_best_weights=True` restores the checkpoint from the lowest *observed* validation loss; it cannot guarantee globally optimal test accuracy.
