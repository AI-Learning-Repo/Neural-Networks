# Section 5 — MNIST classification and early stopping

The Python code blocks are shown in execution order. To run the exercise in Google Colab, copy each Python block into a code cell and execute the cells from top to bottom. Results from model training may vary.

## Coding task

Load and normalize MNIST, split the original training examples into 48,000 train and 12,000 validation, and reserve the independent 10,000 test images. Create `Flatten → Dense(128,ReLU) → Dense(10,softmax)`; use Adam, sparse categorical cross-entropy and `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`. Interpret the training and validation losses. Optionally plot the curves (plot not part of assessment). The maximum is 20 epochs; early stopping may or may not activate depending on training.

## Required outputs and verification

- Print the training, validation and test shapes: 48,000, 12,000 and 10,000 images respectively.
- Show `model.summary()` with Flatten, Dense(128, ReLU) and Dense(10, softmax), totaling 101,770 parameters.
- Show the training log, recorded training and validation losses, and final test loss and accuracy.
- Check that images are normalized, labels are integer class IDs, and the loss is sparse categorical cross-entropy.
- Use validation data to monitor training; reserve the test set for final evaluation.
- Provide your interpretation answers. A loss plot is optional.

## Starter code

```python
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# TODO: Normalize image pixel values to the range 0–1

# TODO: Split the original training data into:
# 48,000 training images
# 12,000 validation images

# 2. Build the DNN
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),

    # TODO: Add a Dense layer with 128 neurons and ReLU

    # TODO: Add an output layer with 10 neurons and Softmax
])

# TODO: Compile the model using:
# Adam optimizer
# sparse_categorical_crossentropy loss
# accuracy metric

# TODO: Configure EarlyStopping:
# monitor validation loss
# patience = 3
# restore the best weights

# TODO: Train for a maximum of 20 epochs
# Use the validation dataset during training

# TODO: Display model.summary()

# TODO: Evaluate the model using the test dataset

# Optional: Plot training and validation loss (plot not part of assessment)
```

## Reference solution — train with early stopping and evaluate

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

## Optional learning curves (plot not part of assessment)

```python
plt.figure(figsize=(7,4))
epochs = range(1, len(history.history['loss']) + 1)
plt.plot(epochs, history.history['loss'],label='Training loss')
plt.plot(epochs, history.history['val_loss'],label='Validation loss')
plt.xlabel('Epoch');plt.ylabel('Cross-entropy loss')
plt.title('MNIST DNN learning curves');plt.legend();plt.grid(alpha=.25)
plt.show()
print('Best validation epoch:',1+int(__import__('numpy').argmin(history.history['val_loss'])))
print('Epochs run:',len(history.history['loss']))
```

## Interpretation prompt

In 1–2 sentences each:

1. Describe the training and validation loss trends in your run. Do they suggest overfitting, and why? You may inspect the recorded loss values instead of plotting them.
2. Explain the roles of the training, validation and test sets, why sparse categorical cross-entropy matches these labels, and what restoring the best weights guarantees.

## Model interpretation answer

The observed trends depend on your run. Falling training loss alongside a sustained rise in validation loss suggests overfitting; if both losses fall, the recorded epochs do not show that divergence.

Training samples update weights; validation monitors training and can determine stopping; test remains separate for final evaluation. Sparse categorical cross-entropy is appropriate here because class labels are encoded as integers rather than one-hot vectors. `restore_best_weights=True` restores the checkpoint from the lowest *observed* validation loss; it cannot guarantee globally optimal test accuracy.
